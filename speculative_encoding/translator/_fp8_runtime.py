"""FP8 E4M3 runtime for speculative-encoding (sm89+ Ada/Hopper/Blackwell/RTX 5xxx)."""

from __future__ import annotations

import math
import os
import threading

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
    except Exception:
        _TensorDescriptor = None
except ImportError:  # pragma: no cover
    triton = None
    _TensorDescriptor = None

from speculative_encoding.translator.model import unit_rms
from speculative_encoding.translator._cuda_ops import get_ops as get_bf16_ops
from speculative_encoding.translator._cuda_ops_fp8 import get_fp8_ops, pdl_enabled

_TMA_CACHE: dict[int, bool] = {}


def _supports_tma(device: torch.device) -> bool:
    if _TensorDescriptor is None:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _TMA_CACHE.get(idx)
    if ok is None:
        major, _ = torch.cuda.get_device_capability(idx)
        ok = major >= 9
        _TMA_CACHE[idx] = ok
    return ok

def _quantize_weight_tensor_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a [N, K] or [E, N, K] weight tensor per matrix to float8_e4m3fn + scalar float32 scale."""

    wf = w.detach().float()
    if wf.ndim == 3:
        amax = wf.abs().amax(dim=(1, 2), keepdim=True)
        scale = (amax / 448.0).clamp(min=1e-12)
        q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return q, scale.reshape(-1).contiguous()
    amax = wf.abs().amax()
    scale = (amax / 448.0).clamp(min=1e-12).reshape(1)
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale.contiguous()


# ---- Tiled window attention kernel -------------------------------------------------------
# Tiled local-window attention for the no-grad executor (``PMT_FAST_TILED_ATTENTION=1`` on top of level 5+).
#
# Rows are token-major (``row = token * streams + stream``) and every query row of token ``t`` reads the contiguous key
# rows ``[first[t] * Sk, (last[t] + 1) * Sk)``. The FlashAttention-2 varlen path runs one sequence per query token
# (``Sq`` rows: 40 of a 128-row tile on a 40-stream target) and re-reads each key row for every token whose window
# covers it (``W`` times). Here a program takes ``BLOCK_M`` consecutive query rows (several tokens), walks the union
# of their key ranges once in ``BLOCK_N`` blocks and masks each row to its own range, so tiles are full and a key block
# is loaded once per query tile.
#
# Same keys, same online softmax (exp2, FP32 accumulators, BF16 ``P @ V``) as FlashAttention-2; only the key block
# boundaries and order differ, so outputs agree to FP32 accumulation rounding before the BF16 output cast. Rows with no
# key (``last < 0``) return zeros.

try:  # CPU-only environments (tests) have no Triton; the op's CPU path is ``tiled_reference``.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None


def head_split(dim: int):
    """``dim`` as a power of two plus a power-of-two tail (96 = 64 + 32), or ``None`` if not expressible (>= 16 each)."""

    head = 1 << (dim.bit_length() - 1)
    tail = dim - head
    if head < 16 or (tail and (tail < 16 or tail & (tail - 1))):
        return None
    return head, tail



if triton is not None:
    _CONFIGS = [triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=w, num_stages=s)
                for m, n, w, s in ((128, 64, 8, 3), (128, 64, 4, 3), (64, 64, 4, 3), (128, 128, 8, 2), (64, 128, 4, 2), (128, 32, 4, 3),
                                   (128, 64, 8, 4), (128, 32, 8, 4), (256, 64, 8, 3), (256, 32, 8, 3), (64, 32, 4, 4))]

    @triton.jit
    def _tiled_self_attention_fp8_tma(Q_d64, Q_d32, KV_d64, KV_d32, O_d64, O_d32, Scale, rows,
                                      HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                                      D0: tl.constexpr, D1: tl.constexpr,
                                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                      NUM_STAGES: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        len_u = (hi - lo).to(tl.uint32)
        t0 = m_start // SQ
        t1 = tl.minimum((m_start + BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ
        qk_scale = tl.load(Scale + h) * (1.4426950408889634 / 65536.0)

        D = D0 + D1
        q_col0 = h * D
        q_col1 = q_col0 + D0
        k_col0 = (HEADS + h) * D
        k_col1 = k_col0 + D0
        v_col0 = (2 * HEADS + h) * D
        v_col1 = v_col0 + D0

        q0 = Q_d64.load([m_start, q_col0])
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            q1 = Q_d32.load([m_start, q_col1])
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        num_steps = tl.cdiv(kv_hi - kv_lo, BLOCK_N)
        for step in tl.range(0, num_steps, num_stages=NUM_STAGES):
            start = kv_lo + step * BLOCK_N
            k0 = KV_d64.load([start, k_col0])
            if D1 > 0:
                k1 = KV_d32.load([start, k_col1])
            v0 = KV_d64.load([start, v_col0])
            if D1 > 0:
                v1 = KV_d32.load([start, v_col1])
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                s = tl.dot(q1, tl.trans(k1), s)
            n = start + tl.arange(0, BLOCK_N)
            s = tl.where((n[None, :] - lo[:, None]).to(tl.uint32) < len_u[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_shift = m_new * qk_scale - 8.0
            p256 = tl.math.exp2(s * qk_scale - m_shift[:, None])
            alpha = tl.math.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha + tl.sum(p256, 1)
            p_fp8 = p256.to(tl.float8e4nv)
            acc0 = tl.dot(p_fp8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                acc1 = tl.dot(p_fp8, v1, acc1 * alpha[:, None])
            m_i = m_new

        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        O_d64.store([m_start, q_col0], tl.clamp(acc0 * inv[:, None], -448.0, 448.0).to(tl.float8e4nv))
        if D1 > 0:
            O_d32.store([m_start, q_col1], tl.clamp(acc1 * inv[:, None], -448.0, 448.0).to(tl.float8e4nv))

    @triton.jit
    def _tiled_cross_attention_fp8_tma(Q_d64, Q_d32, KV_d64, KV_d32, O_d64, O_d32, Scale, First, Last, rows, Sk,
                                       HEADS: tl.constexpr, SQ: tl.constexpr,
                                       D0: tl.constexpr, D1: tl.constexpr,
                                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                       NUM_STAGES: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = tl.where(row_ok, m // SQ, 0)
        first = tl.load(First + token, mask=row_ok, other=0)
        last = tl.load(Last + token, mask=row_ok, other=-1)
        lo = first * Sk
        hi = tl.where(last >= first, (last + 1) * Sk, lo)
        t0 = m_start // SQ
        t1 = tl.minimum((m_start + BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        f0 = tl.load(First + t0)
        f1 = tl.load(First + t1)
        l1 = tl.load(Last + t1)
        kv_lo = f0 * Sk
        kv_hi = tl.where(l1 >= f1, (l1 + 1) * Sk, 0)
        len_u = (hi - lo).to(tl.uint32)
        qk_scale = tl.load(Scale + h) * (1.4426950408889634 / 65536.0)

        D = D0 + D1
        k_col0 = h * D
        k_col1 = k_col0 + D0
        v_col0 = (HEADS + h) * D
        v_col1 = v_col0 + D0

        q0 = Q_d64.load([m_start, k_col0])
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            q1 = Q_d32.load([m_start, k_col1])
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        num_steps = tl.cdiv(tl.maximum(kv_hi - kv_lo, 0), BLOCK_N)
        for step in tl.range(0, num_steps, num_stages=NUM_STAGES):
            start = kv_lo + step * BLOCK_N
            k0 = KV_d64.load([start, k_col0])
            if D1 > 0:
                k1 = KV_d32.load([start, k_col1])
            v0 = KV_d64.load([start, v_col0])
            if D1 > 0:
                v1 = KV_d32.load([start, v_col1])
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                s = tl.dot(q1, tl.trans(k1), s)
            n = start + tl.arange(0, BLOCK_N)
            s = tl.where((n[None, :] - lo[:, None]).to(tl.uint32) < len_u[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_shift = m_new * qk_scale - 8.0
            p256 = tl.math.exp2(s * qk_scale - m_shift[:, None])
            alpha = tl.math.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha + tl.sum(p256, 1)
            p_fp8 = p256.to(tl.float8e4nv)
            acc0 = tl.dot(p_fp8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                acc1 = tl.dot(p_fp8, v1, acc1 * alpha[:, None])
            m_i = m_new

        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        O_d64.store([m_start, k_col0], tl.clamp(acc0 * inv[:, None], -448.0, 448.0).to(tl.float8e4nv))
        if D1 > 0:
            O_d32.store([m_start, k_col1], tl.clamp(acc1 * inv[:, None], -448.0, 448.0).to(tl.float8e4nv))

    _FP8_ATTN_CONFIGS = [
        triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=w, num_stages=s)
        for m, n, w, s in (
            (32, 32, 1, 2), (32, 32, 2, 2), (32, 32, 4, 2), (32, 64, 2, 3), (32, 64, 4, 3),
            (64, 32, 2, 3), (64, 32, 4, 3), (64, 64, 4, 3), (64, 64, 4, 4), (64, 64, 4, 2), (64, 128, 4, 2),
            (128, 64, 4, 3), (128, 64, 8, 3), (128, 128, 8, 2), (128, 32, 4, 3),
        )
    ]

    _FP8_SELF_CONFIGS = [
        triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=w, num_stages=s)
        for m, n, w, s in (
            (64, 64, 4, 3), (64, 64, 4, 2), (64, 32, 4, 3), (32, 32, 1, 2), (32, 32, 2, 2),
            (128, 64, 4, 3), (128, 64, 8, 3),
        )
    ]

    @triton.autotune(configs=_FP8_SELF_CONFIGS, key=["SQ", "W", "D0", "D1", "rows_bucket"])
    @triton.jit
    def _tiled_self_attention_fp8_qkv(Q, K, V, O, Scale, rows, rows_bucket,
                                      sqr, sqh, skr, skh, svr, svh, sor, soh,
                                      HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                                      D0: tl.constexpr, D1: tl.constexpr,
                                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        lo_u = lo.to(tl.uint32)
        span_u = (hi - lo).to(tl.uint32)
        t0 = (pid * BLOCK_M) // SQ
        t1 = tl.minimum(((pid + 1) * BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ
        inner_lo = tl.maximum(t1 - (W - 1), 0) * SQ
        inner_hi = (t0 + 1) * SQ
        qk_scale = tl.load(Scale + h) * (1.4426950408889634 / 65536.0)
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[None, :] * skr + h * skh + d0[:, None], mask=n_ok[None, :], other=0.0)
            s = tl.dot(q0, k0)
            if D1 > 0:
                k1 = tl.load(K + n64[None, :] * skr + h * skh + d1[:, None], mask=n_ok[None, :], other=0.0)
                s = tl.dot(q1, k1, s)
            if (start < inner_lo) | (start + BLOCK_N > inner_hi):
                allowed = (n[None, :].to(tl.uint32) - lo_u[:, None]) < span_u[:, None]
                s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_shift = m_new * qk_scale - 8.0
            p256 = tl.math.exp2(s * qk_scale - m_shift[:, None])
            alpha = tl.math.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha + tl.sum(p256, 1)
            p_fp8 = p256.to(tl.float8e4nv)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p_fp8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p_fp8, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        out = O + m[:, None].to(tl.int64) * sor + h * soh
        tl.store(out + d0[None, :], tl.clamp(acc0 * inv[:, None], -448.0, 448.0).to(tl.float8e4nv), mask=row_ok[:, None])
        if D1 > 0:
            tl.store(out + d1[None, :], tl.clamp(acc1 * inv[:, None], -448.0, 448.0).to(tl.float8e4nv), mask=row_ok[:, None])

    @triton.autotune(configs=_FP8_ATTN_CONFIGS, key=["SQ", "SK", "D0", "D1", "rows_bucket"])
    @triton.jit
    def _tiled_window_attention_fp8_qkv(Q, K, V, O, Scale, First, Last, rows, rows_bucket,
                                        sqr, sqh, skr, skh, svr, svh, sor, soh,
                                        HEADS: tl.constexpr, SQ: tl.constexpr, SK: tl.constexpr,
                                        D0: tl.constexpr, D1: tl.constexpr,
                                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = tl.where(row_ok, m // SQ, 0)
        first = tl.load(First + token, mask=row_ok, other=0)
        last = tl.load(Last + token, mask=row_ok, other=-1)
        lo = first * SK
        hi = tl.where(last >= first, (last + 1) * SK, lo)
        lo_u = lo.to(tl.uint32)
        span_u = (hi - lo).to(tl.uint32)
        t0 = (pid * BLOCK_M) // SQ
        t1 = tl.minimum(((pid + 1) * BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        f0 = tl.load(First + t0)
        l0 = tl.load(Last + t0)
        f1 = tl.load(First + t1)
        l1 = tl.load(Last + t1)
        kv_lo = f0 * SK
        kv_hi = tl.where(l1 >= f1, (l1 + 1) * SK, 0)
        inner_lo = f1 * SK
        inner_hi = tl.where(l0 >= f0, (l0 + 1) * SK, 0)
        qk_scale = tl.load(Scale + h) * (1.4426950408889634 / 65536.0)
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[None, :] * skr + h * skh + d0[:, None], mask=n_ok[None, :], other=0.0)
            s = tl.dot(q0, k0)
            if D1 > 0:
                k1 = tl.load(K + n64[None, :] * skr + h * skh + d1[:, None], mask=n_ok[None, :], other=0.0)
                s = tl.dot(q1, k1, s)
            if (start < inner_lo) | (start + BLOCK_N > inner_hi):
                allowed = (n[None, :].to(tl.uint32) - lo_u[:, None]) < span_u[:, None]
                s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_shift = m_new * qk_scale - 8.0
            p256 = tl.math.exp2(s * qk_scale - m_shift[:, None])
            alpha = tl.math.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha + tl.sum(p256, 1)
            p_fp8 = p256.to(tl.float8e4nv)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p_fp8, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p_fp8, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        out = O + m[:, None].to(tl.int64) * sor + h * soh
        tl.store(out + d0[None, :], tl.clamp(acc0 * inv[:, None], -448.0, 448.0).to(tl.float8e4nv), mask=row_ok[:, None])
        if D1 > 0:
            tl.store(out + d1[None, :], tl.clamp(acc1 * inv[:, None], -448.0, 448.0).to(tl.float8e4nv), mask=row_ok[:, None])


def tiled_window_attention_fp8_qkv_into(query, keys, values, out_fp8, exp_scale, first, last,
                                        query_streams: int, key_streams: int,
                                        strided: bool = False, window: int = 8,
                                        qkv_packed: torch.Tensor | None = None,
                                        kv_packed: torch.Tensor | None = None,
                                        tma_descs: tuple | None = None):
    rows, heads, dim = query.shape
    D0, D1 = head_split(dim)
    query, keys, values = (t if t.stride(-1) == 1 else t.contiguous() for t in (query, keys, values))
    if rows == 0:
        return out_fp8
    out_3d = out_fp8.view(rows, heads, dim)
    use_tma = (
        _supports_tma(query.device)
        and dim % 16 == 0
        and D0 % 16 == 0
        and (D1 == 0 or D1 % 16 == 0)
    )
    with torch.cuda.device(query.device):
        if strided and query_streams == key_streams:
            if (
                use_tma
                and qkv_packed is not None
                and qkv_packed.is_contiguous()
                and qkv_packed.data_ptr() % 16 == 0
                and out_fp8.is_contiguous()
                and out_fp8.data_ptr() % 16 == 0
            ):
                bm, bn, warps, stages = 64, 64, 4, 3
                if tma_descs is not None:
                    q_d64, q_d32, kv_d64, kv_d32, o_d64, o_d32 = tma_descs
                else:
                    qkv_2d = qkv_packed.view(rows, 3 * heads * dim)
                    out_2d = out_fp8.view(rows, heads * dim)
                    q_d64 = _TensorDescriptor.from_tensor(qkv_2d, [bm, D0])
                    kv_d64 = q_d64
                    o_d64 = _TensorDescriptor.from_tensor(out_2d, [bm, D0])
                    q_d32 = _TensorDescriptor.from_tensor(qkv_2d, [bm, D1]) if D1 > 0 else q_d64
                    kv_d32 = q_d32
                    o_d32 = _TensorDescriptor.from_tensor(out_2d, [bm, D1]) if D1 > 0 else o_d64
                _tiled_self_attention_fp8_tma[(triton.cdiv(rows, bm) * heads,)](
                    q_d64, q_d32, kv_d64, kv_d32, o_d64, o_d32, exp_scale, rows,
                    HEADS=int(heads), SQ=int(query_streams), W=int(window),
                    D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn, NUM_STAGES=stages,
                    num_warps=warps, num_stages=stages,
                )
                return out_fp8
            rows_bucket = 1 if rows < 65536 else 2
            grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]) * heads,)  # noqa: E731
            _tiled_self_attention_fp8_qkv[grid](
                query, keys, values, out_3d, exp_scale, rows, rows_bucket,
                query.stride(0), query.stride(1), keys.stride(0), keys.stride(1),
                values.stride(0), values.stride(1), out_3d.stride(0), out_3d.stride(1),
                HEADS=int(heads), SQ=int(query_streams), W=int(window), D0=D0, D1=D1,
            )
        else:
            if (
                use_tma
                and kv_packed is not None
                and query.is_contiguous()
                and kv_packed.is_contiguous()
                and out_fp8.is_contiguous()
                and query.data_ptr() % 16 == 0
                and kv_packed.data_ptr() % 16 == 0
                and out_fp8.data_ptr() % 16 == 0
            ):
                bm, bn, warps, stages = 64, 64, 4, 3
                if tma_descs is not None:
                    q_d64, q_d32, kv_d64, kv_d32, o_d64, o_d32 = tma_descs
                else:
                    q_2d = query.view(rows, heads * dim)
                    kv_2d = kv_packed.view(keys.shape[0], 2 * heads * dim)
                    out_2d = out_fp8.view(rows, heads * dim)
                    q_d64 = _TensorDescriptor.from_tensor(q_2d, [bm, D0])
                    kv_d64 = _TensorDescriptor.from_tensor(kv_2d, [bn, D0])
                    o_d64 = _TensorDescriptor.from_tensor(out_2d, [bm, D0])
                    q_d32 = _TensorDescriptor.from_tensor(q_2d, [bm, D1]) if D1 > 0 else q_d64
                    kv_d32 = _TensorDescriptor.from_tensor(kv_2d, [bn, D1]) if D1 > 0 else kv_d64
                    o_d32 = _TensorDescriptor.from_tensor(out_2d, [bm, D1]) if D1 > 0 else o_d64
                _tiled_cross_attention_fp8_tma[(triton.cdiv(rows, bm) * heads,)](
                    q_d64, q_d32, kv_d64, kv_d32, o_d64, o_d32, exp_scale, first, last, rows, int(key_streams),
                    HEADS=int(heads), SQ=int(query_streams),
                    D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn, NUM_STAGES=stages,
                    num_warps=warps, num_stages=stages,
                )
                return out_fp8
            rows_bucket = 1 if rows < 65536 else 2
            grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]) * heads,)  # noqa: E731
            _tiled_window_attention_fp8_qkv[grid](
                query, keys, values, out_3d, exp_scale, first, last, rows, rows_bucket,
                query.stride(0), query.stride(1), keys.stride(0), keys.stride(1), values.stride(0), values.stride(1),
                out_3d.stride(0), out_3d.stride(1),
                HEADS=int(heads), SQ=int(query_streams), SK=int(key_streams), D0=D0, D1=D1,
            )
    return out_fp8



def _block_fast_cache_fp8(block, state, memory_state, dtype, want_fp8: bool = False):
    key = (
        id(state), state._version,
        None if memory_state is None else id(memory_state),
        None if memory_state is None else memory_state._version,
        dtype,
        want_fp8,
        tuple(p._version for p in block.parameters()),
    )
    if block.__dict__.get("_fast_block_fp8_key") == key:
        return block.__dict__["_fast_block_fp8_cache"]
    ffn = block.ffn
    up = down = up_t = down_t = dense_up = dense_dn = None
    self_shift = block.self_state_map(state).detach().to(dtype).contiguous()
    ffn_shift = block.ffn_state_map(state).detach().to(dtype).contiguous()
    shift_logits = ffn.state_router(unit_rms(ffn_shift).to(ffn.state_router.weight.dtype)).detach().float().contiguous()
    c = {
        "norm_self_w": block.norm_self.weight.detach().to(dtype).contiguous(),
        "norm_self_eps": float(block.norm_self.eps),
        "self_shift": self_shift,
        "self_qkv_w": block.self_attn.qkv.weight.detach().to(dtype).contiguous(),
        "self_out_w": block.self_attn.out.weight.detach().to(dtype).contiguous(),
        "self_scale": block.self_attn.logit_scale.detach().float().contiguous(),
        "self_heads": int(block.self_attn.heads),
        "norm_ffn_w": block.norm_ffn.weight.detach().to(dtype).contiguous(),
        "norm_ffn_eps": float(block.norm_ffn.eps),
        "ffn_shift": ffn_shift,
        "router_w": ffn.router.weight.detach().to(dtype).contiguous(),
        "shift_logits": shift_logits,
        "sel_bias": ffn.selection_bias.detach().float().contiguous(),
        "up": up, "down": down, "up_t": up_t, "down_t": down_t,
        "dense_up": dense_up, "dense_dn": dense_dn,
        "experts": int(ffn.experts),
    }
    if memory_state is not None:
        c.update({
            "norm_cross_w": block.norm_cross.weight.detach().to(dtype).contiguous(),
            "norm_cross_eps": float(block.norm_cross.eps),
            "cross_shift": block.cross_state_map(state).detach().to(dtype).contiguous(),
            "cross_q_w": block.cross_attn.query.weight.detach().to(dtype).contiguous(),
            "cross_out_w": block.cross_attn.out.weight.detach().to(dtype).contiguous(),
            "cross_scale": block.cross_attn.logit_scale.detach().float().contiguous(),
            "cross_heads": int(block.cross_attn.heads),
            "mem_shift": block.memory_state_map(memory_state).detach().to(dtype).contiguous(),
            "mem_norm_w": block.cross_attn.memory_norm.weight.detach().to(dtype).contiguous(),
            "mem_norm_eps": float(block.cross_attn.memory_norm.eps),
            "cross_mkv_w": block.cross_attn.memory_kv.weight.detach().to(dtype).contiguous(),
        })
    if want_fp8:
        c["self_scale_exp"] = c["self_scale"].exp().contiguous()
        c["self_qkv_fp8"], c["self_qkv_sc"] = _quantize_weight_tensor_fp8(block.self_attn.qkv.weight)
        c["self_out_fp8"], c["self_out_sc"] = _quantize_weight_tensor_fp8(block.self_attn.out.weight)
        c["dense_up_fp8"], c["dense_up_sc"] = _quantize_weight_tensor_fp8(ffn.up.weight)
        c["dense_dn_fp8"], c["dense_dn_sc"] = _quantize_weight_tensor_fp8(ffn.down.weight)
        c["up_t_fp8"], c["up_t_sc"] = _quantize_weight_tensor_fp8(ffn.expert_up.detach().transpose(1, 2))
        c["dn_t_fp8"], c["dn_t_sc"] = _quantize_weight_tensor_fp8(ffn.expert_down.detach().transpose(1, 2))
        # One 256-byte row per expert scale: the per-expert cuBLASLt loops index scales by stride(0), and a pointer at a
        # 4-byte offset into a packed [E] vector fails on sm90 with CUBLAS_STATUS_NOT_SUPPORTED.
        c["up_t_sc_rows"] = torch.nn.functional.pad(c["up_t_sc"][:, None], (0, 63)).contiguous()
        c["dn_t_sc_rows"] = torch.nn.functional.pad(c["dn_t_sc"][:, None], (0, 63)).contiguous()

        if memory_state is not None:
            c["cross_scale_exp"] = c["cross_scale"].exp().contiguous()
            c["cross_q_fp8"], c["cross_q_sc"] = _quantize_weight_tensor_fp8(block.cross_attn.query.weight)
            c["cross_mkv_fp8"], c["cross_mkv_sc"] = _quantize_weight_tensor_fp8(block.cross_attn.memory_kv.weight)
            c["cross_out_fp8"], c["cross_out_sc"] = _quantize_weight_tensor_fp8(block.cross_attn.out.weight)
    block.__dict__["_fast_block_fp8_cache"] = c
    block.__dict__["_fast_block_fp8_key"] = key
    return c



_FP8_SCALES_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _fp8_act_scales(device: torch.device):
    idx = device.index or 0
    s = _FP8_SCALES_CACHE.get(idx)
    if s is None:
        # scale_a = 0.125 (inv = 8.0) covers [-56, +56] with full 3-bit E4M3 mantissa down to 0.002.
        # For GELU intermediate h: scale_d = 4.0 (inv = 0.25) covers [-112, +112] down to 0.004.
        # For QKV/KV FP8 projections: scale_d = 8.0 (same 0.125 quantum as activations!).
        sc_a = torch.tensor([0.125], device=device, dtype=torch.float32)
        sc_hd = torch.tensor([4.0], device=device, dtype=torch.float32)
        sc_ha = torch.tensor([0.25], device=device, dtype=torch.float32)
        sc_qd = torch.tensor([8.0], device=device, dtype=torch.float32)
        s = (sc_a, sc_hd, sc_ha, sc_qd)
        _FP8_SCALES_CACHE[idx] = s
    return s


_FP8_WORKSPACES_TL = threading.local()


def _get_fp8_workspace(device: torch.device, rows: int, width: int, ffn_dim: int, mem_rows: int, dtype):
    cache = getattr(_FP8_WORKSPACES_TL, "ws", None)
    if cache is None:
        cache = {}
        _FP8_WORKSPACES_TL.ws = cache
    dev_idx = device.index or 0
    ws = cache.get(dev_idx)
    if ws is None:
        ws = {
            "rows": 0, "width": 0, "ffn_dim": 0, "mem_rows": 0, "dtype": None,
            "aux_stream": torch.cuda.Stream(device=device),
            "ev_router": torch.cuda.Event(),
            "ev_offs": torch.cuda.Event(),
            "ev_gather": torch.cuda.Event(),
            "buf_offs": torch.empty((8,), device=device, dtype=torch.int32),
            "buf_cu9": torch.empty((9,), device=device, dtype=torch.int32),
        }
        cache[dev_idx] = ws
    if ws["rows"] < rows or ws["width"] != width or ws["ffn_dim"] != ffn_dim or ws["dtype"] != dtype:
        ws["rows"] = rows
        ws["width"] = width
        ws["ffn_dim"] = ffn_dim
        ws["dtype"] = dtype
        ws["buf_norm_fp8"] = torch.empty((rows, width), device=device, dtype=torch.float8_e4m3fn)
        ws["buf_qkv_fp8"] = torch.empty((rows, width * 3), device=device, dtype=torch.float8_e4m3fn)
        ws["buf_q_cross_fp8"] = torch.empty((rows, width), device=device, dtype=torch.float8_e4m3fn)
        ws["buf_proj"] = torch.empty((rows, width), device=device, dtype=dtype)
        ws["buf_z_fp8"] = torch.empty((rows, width), device=device, dtype=torch.float8_e4m3fn)
        ws["buf_chosen"] = torch.empty((rows, 2), device=device, dtype=torch.int32)
        ws["buf_weights"] = torch.empty((rows, 2), device=device, dtype=torch.float32)
        ws["buf_order"] = torch.empty((rows * 2,), device=device, dtype=torch.int32)
        ws["buf_inv_order"] = torch.empty((rows * 2,), device=device, dtype=torch.int32)
        ws["buf_z_sorted_fp8"] = torch.empty((rows * 2, width), device=device, dtype=torch.float8_e4m3fn)
        ws["buf_y_sorted"] = torch.empty((rows * 2, width), device=device, dtype=dtype)
        ws["buf_dh_fp8"] = torch.empty((rows, ffn_dim), device=device, dtype=torch.float8_e4m3fn)
        ws["buf_moe_h_fp8"] = torch.empty((rows * 2, ffn_dim), device=device, dtype=torch.float8_e4m3fn)
        ws["buf_dense"] = torch.empty((rows, width), device=device, dtype=dtype)
    if mem_rows > 0 and (ws["mem_rows"] < mem_rows or ws["width"] != width):
        ws["mem_rows"] = mem_rows
        ws["buf_mem_fp8"] = torch.empty((mem_rows, width), device=device, dtype=torch.float8_e4m3fn)
        ws["buf_kv_fp8"] = torch.empty((mem_rows, width * 2), device=device, dtype=torch.float8_e4m3fn)
    return ws


def run_fast_blocks_fp8(blocks, x, state, layout, memory=None, memory_state=None, start_tok=None):
    from speculative_encoding.translator._cuda_ops_fp8 import get_fp8_ops as get_ops, pdl_enabled
    from speculative_encoding.translator.kernels import _host_offs

    ops = get_ops()
    device = x.device
    dtype = x.dtype
    use_pdl = pdl_enabled(device)
    # Fast FP8 accumulation is accurate on sm100 (rel RMS vs BF16 0.012) but not on sm90 (0.041; 0.012 without it).
    fast_accum = torch.cuda.get_device_capability(device)[0] >= 10
    inv_act = 8.0
    sc_act, sc_hd, sc_ha, sc_qd = _fp8_act_scales(device)

    rows = layout.tokens * layout.streams
    width = x.shape[-1]
    Sq = layout.streams
    H = 8
    D = width // H
    W = layout.self_plan.window
    cos = layout.rope[0].contiguous()
    sin = layout.rope[1].contiguous()
    self_first = layout.self_plan.native.token_first
    self_last = layout.self_plan.native.token_last

    has_mem = memory is not None
    mem_rows = 0
    if has_mem:
        mem_c = memory.contiguous()
        T_src, Sk, _ = mem_c.shape
        mem_rows = T_src * Sk
        mcos = layout.memory_rope[0].contiguous()
        msin = layout.memory_rope[1].contiguous()
        cross_first = layout.cross_plan.native.token_first
        cross_last = layout.cross_plan.native.token_last

    caches = [_block_fast_cache_fp8(b, state, memory_state if has_mem else None, dtype, want_fp8=True) for b in blocks]
    n_blocks = len(caches)
    ffn_dim = caches[0]["dense_up_fp8"].shape[0]
    ws = _get_fp8_workspace(device, rows, width, ffn_dim, mem_rows, dtype)

    buf_norm_fp8 = ws["buf_norm_fp8"][:rows]
    buf_qkv_fp8 = ws["buf_qkv_fp8"][:rows]
    buf_proj = ws["buf_proj"][:rows]
    buf_z_fp8 = ws["buf_z_fp8"][:rows]
    buf_chosen = ws["buf_chosen"][:rows]
    buf_weights = ws["buf_weights"][:rows]
    buf_offs = ws["buf_offs"]
    buf_cu9 = ws["buf_cu9"]
    buf_order = ws["buf_order"][:rows * 2]
    buf_inv_order = ws["buf_inv_order"][:rows * 2]
    buf_z_sorted_fp8 = ws["buf_z_sorted_fp8"][:rows * 2]
    buf_y_sorted = ws["buf_y_sorted"][:rows * 2]
    buf_dh_fp8 = ws["buf_dh_fp8"][:rows]
    buf_moe_h_fp8 = ws["buf_moe_h_fp8"][:rows * 2]
    buf_dense = ws["buf_dense"][:rows]
    if has_mem:
        buf_mem_fp8 = ws["buf_mem_fp8"][:mem_rows]
        buf_kv_fp8 = ws["buf_kv_fp8"][:mem_rows]
        buf_q_cross_fp8 = ws["buf_q_cross_fp8"][:rows]

    if start_tok is not None:
        x = torch.empty((rows, width), device=device, dtype=dtype)
        ops.expand_init_norm_d768_fp8_s(
            start_tok.contiguous(), caches[0]["norm_self_w"], caches[0]["self_shift"],
            x, buf_norm_fp8, caches[0]["norm_self_eps"], inv_act, Sq, use_pdl,
        )
    else:
        x = x.contiguous().clone()
        ops.residual_rmsnorm_shift_d768_fp8_s(
            x, x, caches[0]["norm_self_w"], caches[0]["self_shift"],
            buf_norm_fp8, caches[0]["norm_self_eps"], inv_act, Sq, False, use_pdl,
        )

    dummy_c = buf_proj
    moe_nstreams = 2
    can_overlap_gather = not torch.cuda.is_current_stream_capturing()
    main_s = torch.cuda.current_stream(device)
    aux_s = ws["aux_stream"]
    ev_router = ws["ev_router"]
    ev_offs = ws["ev_offs"]
    ev_gather = ws["ev_gather"]

    self_tma_descs = cross_tma_descs = None
    if _supports_tma(device) and rows > 0 and D == 96:
        o_d64 = _TensorDescriptor.from_tensor(buf_norm_fp8, [64, 64])
        o_d32 = _TensorDescriptor.from_tensor(buf_norm_fp8, [64, 32])
        qkv_d64 = _TensorDescriptor.from_tensor(buf_qkv_fp8, [64, 64])
        qkv_d32 = _TensorDescriptor.from_tensor(buf_qkv_fp8, [64, 32])
        self_tma_descs = (qkv_d64, qkv_d32, qkv_d64, qkv_d32, o_d64, o_d32)
        if has_mem and mem_rows > 0:
            qc_d64 = _TensorDescriptor.from_tensor(buf_q_cross_fp8, [64, 64])
            qc_d32 = _TensorDescriptor.from_tensor(buf_q_cross_fp8, [64, 32])
            kv_d64 = _TensorDescriptor.from_tensor(buf_kv_fp8, [64, 64])
            kv_d32 = _TensorDescriptor.from_tensor(buf_kv_fp8, [64, 32])
            cross_tma_descs = (qc_d64, qc_d32, kv_d64, kv_d32, o_d64, o_d32)

    for idx, c in enumerate(caches):
        ops.cublaslt_fp8_gemm_s(
            buf_norm_fp8, c["self_qkv_fp8"], sc_act, c["self_qkv_sc"],
            buf_qkv_fp8, sc_qd, dummy_c, False, True, False, fast_accum,
        )
        ops.qknorm_rope_inplace_fp8(buf_qkv_fp8, cos, sin, Sq, H, D, 0, use_pdl)
        q_s, k_s, v_s = buf_qkv_fp8.view(rows, 3, H, D).unbind(1)
        tiled_window_attention_fp8_qkv_into(
            q_s, k_s, v_s, buf_norm_fp8, c["self_scale_exp"], self_first, self_last,
            Sq, Sq, strided=True, window=W, qkv_packed=buf_qkv_fp8, tma_descs=self_tma_descs,
        )
        if has_mem:
            ops.cublaslt_fp8_gemm_s(
                buf_norm_fp8, c["self_out_fp8"], sc_act, c["self_out_sc"],
                x, sc_hd, x, False, False, True, fast_accum,
            )
            ops.residual_rmsnorm_shift_d768_fp8_s(
                x, x, c["norm_cross_w"], c["cross_shift"],
                buf_norm_fp8, c["norm_cross_eps"], inv_act, Sq, False, use_pdl,
            )
            ops.cublaslt_fp8_gemm_s(
                buf_norm_fp8, c["cross_q_fp8"], sc_act, c["cross_q_sc"],
                buf_q_cross_fp8, sc_qd, dummy_c, False, True, False, fast_accum,
            )
            ops.qknorm_rope_inplace_fp8(buf_q_cross_fp8, cos, sin, Sq, H, D, 1, use_pdl)
            ops.preshift_rmsnorm_d768_fp8_s(
                mem_c, c["mem_shift"], c["mem_norm_w"], buf_mem_fp8, c["mem_norm_eps"], inv_act, Sk, use_pdl
            )
            ops.cublaslt_fp8_gemm_s(
                buf_mem_fp8, c["cross_mkv_fp8"], sc_act, c["cross_mkv_sc"],
                buf_kv_fp8, sc_qd, dummy_c, False, True, False, fast_accum,
            )
            ops.qknorm_rope_inplace_fp8(buf_kv_fp8, mcos, msin, Sk, H, D, 2, use_pdl)
            k_c, v_c = buf_kv_fp8.view(T_src * Sk, 2, H, D).unbind(1)
            tiled_window_attention_fp8_qkv_into(
                buf_q_cross_fp8.view(rows, H, D), k_c, v_c, buf_norm_fp8, c["cross_scale_exp"],
                cross_first, cross_last, Sq, Sk, strided=False, window=W, kv_packed=buf_kv_fp8,
                tma_descs=cross_tma_descs,
            )
            ops.cublaslt_fp8_gemm_s(
                buf_norm_fp8, c["cross_out_fp8"], sc_act, c["cross_out_sc"],
                x, sc_hd, x, False, False, True, fast_accum,
            )
            ops.residual_rmsnorm_shift_router_d768_fp8_s(
                x, x, c["norm_ffn_w"], c["ffn_shift"],
                c["router_w"], c["shift_logits"], c["sel_bias"],
                buf_z_fp8, buf_chosen, buf_weights, c["norm_ffn_eps"], inv_act, Sq, False, use_pdl,
            )
        else:
            ops.cublaslt_fp8_gemm_s(
                buf_norm_fp8, c["self_out_fp8"], sc_act, c["self_out_sc"],
                x, sc_hd, x, False, False, True, fast_accum,
            )
            ops.residual_rmsnorm_shift_router_d768_fp8_s(
                x, x, c["norm_ffn_w"], c["ffn_shift"],
                c["router_w"], c["shift_logits"], c["sel_bias"],
                buf_z_fp8, buf_chosen, buf_weights, c["norm_ffn_eps"], inv_act, Sq, False, use_pdl,
            )

        host_offs = _host_offs(8)
        if can_overlap_gather:
            ev_router.record(main_s)
            with torch.cuda.stream(aux_s):
                aux_s.wait_event(ev_router)
                ops.dispatch_meta_e8_cuda(buf_chosen.reshape(-1), buf_offs, buf_order, buf_inv_order, use_pdl)
                host_offs.copy_(buf_offs, non_blocking=True)
                ev_offs.record(aux_s)
                ops.moe_gather_fp8(buf_z_fp8, buf_order, buf_z_sorted_fp8, 2, use_pdl)
                ev_gather.record(aux_s)
            ops.cublaslt_fp8_gemm_s(
                buf_z_fp8, c["dense_up_fp8"], sc_act, c["dense_up_sc"],
                buf_dh_fp8, sc_hd, dummy_c, True, True, False, fast_accum,
            )
            ops.cublaslt_fp8_gemm_s(
                buf_dh_fp8, c["dense_dn_fp8"], sc_ha, c["dense_dn_sc"],
                x, sc_hd, x, False, False, True, fast_accum,
            )
            main_s.wait_event(ev_gather)
            ev_offs.synchronize()
        else:
            ops.dispatch_meta_e8_cuda(buf_chosen.reshape(-1), buf_offs, buf_order, buf_inv_order, use_pdl)
            host_offs.copy_(buf_offs, non_blocking=True)
            ev_offs.record(main_s)
            ops.moe_gather_fp8(buf_z_fp8, buf_order, buf_z_sorted_fp8, 2, use_pdl)
            ops.cublaslt_fp8_gemm_s(
                buf_z_fp8, c["dense_up_fp8"], sc_act, c["dense_up_sc"],
                buf_dh_fp8, sc_hd, dummy_c, True, True, False, fast_accum,
            )
            ops.cublaslt_fp8_gemm_s(
                buf_dh_fp8, c["dense_dn_fp8"], sc_ha, c["dense_dn_sc"],
                x, sc_hd, x, False, False, True, fast_accum,
            )
            ev_offs.synchronize()

        ops.moe_cublaslt_ffn_fp8_s(
            buf_z_sorted_fp8, sc_act,
            c["up_t_fp8"], c["up_t_sc_rows"],
            c["dn_t_fp8"], c["dn_t_sc_rows"],
            sc_hd, sc_ha,
            buf_moe_h_fp8, buf_y_sorted, host_offs.tolist(), moe_nstreams, fast_accum,
        )

        if idx + 1 < n_blocks:
            nc = caches[idx + 1]
            ops.moe_combine_next_norm_d768_fp8_s(
                buf_y_sorted, buf_inv_order, buf_weights, x, x,
                nc["norm_self_w"], nc["self_shift"], x, buf_norm_fp8, nc["norm_self_eps"], inv_act, Sq, False, use_pdl,
            )
        else:
            get_bf16_ops().moe_combine_add_bf16(
                buf_y_sorted, buf_inv_order, buf_weights, x, x, x, False, use_pdl,
            )
    return x


