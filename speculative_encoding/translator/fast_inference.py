"""No-grad inference executor: local-window attention without gathered key windows.

Based on Jeff Zheng's native-window executor. The eager path (``model.window_attention``)
copies each chunk's key window and runs one dense masked SDPA per chunk. Here PyTorch's CUTLASS
memory-efficient kernel runs in its packed variable-length form instead: every query token's
rows form one sequence, and its key interval (``seqstart_k`` + ``seqlen_k``, intervals may
overlap) is its own window, read in place.

Exactness: each interval starts on the same 64-key block grid as the eager chunk's window, so
the kernel visits the same key blocks in the same order as the eager call, minus blocks that
are fully masked for the row (which add exact zeros there). Keys are front-padded by ``window``
tokens so no interval starts before row 0. The kernel ABI is private: Torch 2.7.0
(the paper's) and 2.11.0 declare it the same way, and ``install`` checks it.

``install(level)`` patches the package process-wide (training is unaffected: every patched path
falls back to eager while gradients are enabled). It resets torch.compile caches so compiled
attention halves retrace with the active implementation. Level 1 is this attention (bitwise);
levels 2-4 add near-exact pieces (see ``LEVELS``). Level 4 compiles each whole block (state
maps, both attention halves, routing, dense FFN, residuals) with the window attention and the
grouped experts as opaque custom ops, so Inductor fuses the element-wise glue around the fast
kernels.
"""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from speculative_encoding import settings
from speculative_encoding.translator import model as M
from speculative_encoding.translator.model import repeat_layers, unit_rms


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
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
    except Exception:
        _TensorDescriptor = None
except ImportError:  # pragma: no cover
    triton = None
    _TensorDescriptor = None

LOG2E = 1.4426950408889634
_LN_LOG2E = 0.36651292058166435  # math.log(LOG2E): exp(logit_scale + _LN_LOG2E) == exp(logit_scale) * LOG2E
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


def head_split(dim: int):
    """``dim`` as a power of two plus a power-of-two tail (96 = 64 + 32), or ``None`` if not expressible (>= 16 each)."""

    head = 1 << (dim.bit_length() - 1)
    tail = dim - head
    if head < 16 or (tail and (tail < 16 or tail & (tail - 1))):
        return None
    return head, tail


if triton is not None:
    _CONFIGS = [triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=w, num_stages=s)
                for m, n, w, s in ((32, 32, 2, 3), (32, 32, 1, 3), (16, 32, 1, 3), (64, 32, 4, 3),
                                   (64, 64, 4, 3), (128, 64, 4, 3), (128, 64, 8, 3), (128, 32, 4, 3))]

    @triton.jit
    def _tiled_self_attention_tma(Q_d64, Q_d32, KV_d64, KV_d32, O_d64, O_d32, rows,
                                  HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                                  D0: tl.constexpr, D1: tl.constexpr,
                                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                  NUM_STAGES: tl.constexpr, PRE_SCALED: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        m = m_start + tl.arange(0, BLOCK_M)
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        t0 = m_start // SQ
        t1 = tl.minimum((m_start + BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ

        D = D0 + D1
        q_col0 = h * D
        q_col1 = q_col0 + D0
        k_col0 = (HEADS + h) * D
        k_col1 = k_col0 + D0
        v_col0 = (2 * HEADS + h) * D
        v_col1 = v_col0 + D0

        q0 = Q_d64.load([m_start, q_col0])
        if not PRE_SCALED:
            q0 = (q0.to(tl.float32) * 1.4426950408889634).to(tl.bfloat16)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            q1 = Q_d32.load([m_start, q_col1])
            if not PRE_SCALED:
                q1 = (q1.to(tl.float32) * 1.4426950408889634).to(tl.bfloat16)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        num_steps = tl.cdiv(kv_hi - kv_lo, BLOCK_N)
        len_u = (hi - lo).to(tl.uint32)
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
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(tl.bfloat16)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new

        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        O_d64.store([m_start, q_col0], (acc0 * inv[:, None]).to(tl.bfloat16))
        if D1 > 0:
            O_d32.store([m_start, q_col1], (acc1 * inv[:, None]).to(tl.bfloat16))

    @triton.jit
    def _tiled_cross_attention_tma(Q_d64, Q_d32, KV_d64, KV_d32, O_d64, O_d32, First, Last, rows, Sk,
                                   HEADS: tl.constexpr, SQ: tl.constexpr,
                                   D0: tl.constexpr, D1: tl.constexpr,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                   NUM_STAGES: tl.constexpr, PRE_SCALED: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m_start = pid * BLOCK_M
        if BLOCK_M == 32 and SQ == 8:
            t0 = pid * 4
            tmax = (rows - 1) // SQ
            f0 = tl.load(First + t0)
            l0 = tl.load(Last + t0)
            f1 = tl.load(First + tl.minimum(t0 + 1, tmax))
            l1 = tl.load(Last + tl.minimum(t0 + 1, tmax))
            f2 = tl.load(First + tl.minimum(t0 + 2, tmax))
            l2 = tl.load(Last + tl.minimum(t0 + 2, tmax))
            f3 = tl.load(First + tl.minimum(t0 + 3, tmax))
            l3 = tl.load(Last + tl.minimum(t0 + 3, tmax))
            lo0 = f0 * Sk
            hi0 = tl.where(l0 >= f0, (l0 + 1) * Sk, lo0)
            lo1 = f1 * Sk
            hi1 = tl.where(l1 >= f1, (l1 + 1) * Sk, lo1)
            lo2 = f2 * Sk
            hi2 = tl.where(l2 >= f2, (l2 + 1) * Sk, lo2)
            lo3 = f3 * Sk
            hi3 = tl.where(l3 >= f3, (l3 + 1) * Sk, lo3)
            kv_lo = tl.minimum(
                tl.minimum(tl.where(hi0 > lo0, lo0, 2147483647), tl.where(hi1 > lo1, lo1, 2147483647)),
                tl.minimum(tl.where(hi2 > lo2, lo2, 2147483647), tl.where(hi3 > lo3, lo3, 2147483647)),
            )
            kv_hi = tl.maximum(tl.maximum(hi0, hi1), tl.maximum(hi2, hi3))
            idx = tl.arange(0, BLOCK_M) // SQ
            lo = tl.where(idx == 0, lo0, tl.where(idx == 1, lo1, tl.where(idx == 2, lo2, lo3)))
            hi = tl.where(idx == 0, hi0, tl.where(idx == 1, hi1, tl.where(idx == 2, hi2, hi3)))
        else:
            m = m_start + tl.arange(0, BLOCK_M)
            row_ok = m < rows
            token = tl.where(row_ok, m // SQ, 0)
            first = tl.load(First + token, mask=row_ok, other=0)
            last = tl.load(Last + token, mask=row_ok, other=-1)
            lo = first * Sk
            hi = tl.where(last >= first, (last + 1) * Sk, lo)
            kv_lo = tl.min(tl.where(hi > lo, lo, 2147483647), 0)
            kv_hi = tl.max(hi, 0)
        len_u = (hi - lo).to(tl.uint32)

        D = D0 + D1
        k_col0 = h * D
        k_col1 = k_col0 + D0
        v_col0 = (HEADS + h) * D
        v_col1 = v_col0 + D0

        q0 = Q_d64.load([m_start, k_col0])
        if not PRE_SCALED:
            q0 = (q0.to(tl.float32) * 1.4426950408889634).to(tl.bfloat16)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            q1 = Q_d32.load([m_start, k_col1])
            if not PRE_SCALED:
                q1 = (q1.to(tl.float32) * 1.4426950408889634).to(tl.bfloat16)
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
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(tl.bfloat16)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new

        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        O_d64.store([m_start, k_col0], (acc0 * inv[:, None]).to(tl.bfloat16))
        if D1 > 0:
            O_d32.store([m_start, k_col1], (acc1 * inv[:, None]).to(tl.bfloat16))

    @triton.jit
    def _tiled_self_attention(Q, K, V, O, rows,
                              sqr, sqh, skr, skh, svr, svh, sor, soh,
                              HEADS: tl.constexpr, SQ: tl.constexpr, W: tl.constexpr,
                              D0: tl.constexpr, D1: tl.constexpr,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                              PRE_SCALED: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = m // SQ
        lo = tl.maximum(token - (W - 1), 0) * SQ
        hi = (token + 1) * SQ
        t0 = (pid * BLOCK_M) // SQ
        t1 = tl.minimum(((pid + 1) * BLOCK_M - 1) // SQ, (rows - 1) // SQ)
        kv_lo = tl.maximum(t0 - (W - 1), 0) * SQ
        kv_hi = (t1 + 1) * SQ
        inner_lo = tl.maximum(t1 - (W - 1), 0) * SQ
        inner_hi = (t0 + 1) * SQ
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        if not PRE_SCALED:
            q0 = (q0.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            if not PRE_SCALED:
                q1 = (q1.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[:, None] * skr + h * skh + d0[None, :], mask=n_ok[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                k1 = tl.load(K + n64[:, None] * skr + h * skh + d1[None, :], mask=n_ok[:, None], other=0.0)
                s = tl.dot(q1, tl.trans(k1), s)
            if (start < inner_lo) | (start + BLOCK_N > inner_hi):
                allowed = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
                s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(V.dtype.element_ty)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        out = O + m[:, None].to(tl.int64) * sor + h * soh
        tl.store(out + d0[None, :], (acc0 * inv[:, None]).to(O.dtype.element_ty), mask=row_ok[:, None])
        if D1 > 0:
            tl.store(out + d1[None, :], (acc1 * inv[:, None]).to(O.dtype.element_ty), mask=row_ok[:, None])

    @triton.autotune(configs=_CONFIGS, key=["Sq", "Sk", "D0", "D1", "rows_bucket", "PRE_SCALED"])
    @triton.jit
    def _tiled_window_attention(Q, K, V, O, First, Last, rows, Sq, Sk, rows_bucket,
                                sqr, sqh, skr, skh, svr, svh, sor, soh,
                                HEADS: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr,
                                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                PRE_SCALED: tl.constexpr):
        pid_all = tl.program_id(0)
        h = pid_all % HEADS
        pid = pid_all // HEADS
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = m < rows
        token = tl.where(row_ok, m // Sq, 0)
        first = tl.load(First + token, mask=row_ok, other=0)
        last = tl.load(Last + token, mask=row_ok, other=-1)
        lo = first * Sk
        hi = tl.where(last >= first, (last + 1) * Sk, lo)  # empty rows (last < 0): no key
        kv_lo = tl.min(tl.where(hi > lo, lo, 2147483647), 0)
        kv_hi = tl.max(hi, 0)
        d0 = tl.arange(0, D0)
        q0 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d0[None, :], mask=row_ok[:, None], other=0.0)
        if not PRE_SCALED:
            q0 = (q0.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
        acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
        if D1 > 0:
            d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(Q + m[:, None].to(tl.int64) * sqr + h * sqh + d1[None, :], mask=row_ok[:, None], other=0.0)
            if not PRE_SCALED:
                q1 = (q1.to(tl.float32) * 1.4426950408889634).to(Q.dtype.element_ty)
            acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(kv_lo, kv_hi, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            n_ok = n < kv_hi
            n64 = n.to(tl.int64)
            k0 = tl.load(K + n64[:, None] * skr + h * skh + d0[None, :], mask=n_ok[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0))
            if D1 > 0:
                k1 = tl.load(K + n64[:, None] * skr + h * skh + d1[None, :], mask=n_ok[:, None], other=0.0)
                s = tl.dot(q1, tl.trans(k1), s)
            allowed = (n[None, :] - lo[:, None]).to(tl.uint32) < (hi - lo)[:, None].to(tl.uint32)
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            p = p.to(V.dtype.element_ty)
            v0 = tl.load(V + n64[:, None] * svr + h * svh + d0[None, :], mask=n_ok[:, None], other=0.0)
            acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
            if D1 > 0:
                v1 = tl.load(V + n64[:, None] * svr + h * svh + d1[None, :], mask=n_ok[:, None], other=0.0)
                acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
            m_i = m_new
        inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
        out = O + m[:, None].to(tl.int64) * sor + h * soh
        tl.store(out + d0[None, :], (acc0 * inv[:, None]).to(O.dtype.element_ty), mask=row_ok[:, None])
        if D1 > 0:
            tl.store(out + d1[None, :], (acc1 * inv[:, None]).to(O.dtype.element_ty), mask=row_ok[:, None])


def tiled_window_attention(query, keys, values, first, last, query_streams: int, key_streams: int,
                           strided: bool = False, window: int = 8, out: torch.Tensor | None = None,
                           q_prescaled: bool = False, qkv_packed: torch.Tensor | None = None,
                           kv_packed: torch.Tensor | None = None):
    """CUDA: ``query`` ``[rows, heads, dim]`` reads ``keys``/``values`` ``[key_rows, heads, dim]``; row ``r`` of token
    ``t = r // query_streams`` reads key rows ``[first[t] * key_streams, (last[t] + 1) * key_streams)``."""

    rows, heads, dim = query.shape
    D0, D1 = head_split(dim)
    query, keys, values = (t if t.stride(-1) == 1 else t.contiguous() for t in (query, keys, values))
    if out is None:
        out = torch.empty(rows, heads, dim, device=query.device, dtype=query.dtype)
    if rows == 0:
        return out
    with torch.cuda.device(query.device):
        use_tma = (
            query.dtype == torch.bfloat16
            and _supports_tma(query.device)
            and (dim * 2) % 16 == 0
            and (D0 * 2) % 16 == 0
            and (D1 == 0 or (D1 * 2) % 16 == 0)
        )
        if strided and query_streams == key_streams:
            if (
                use_tma
                and qkv_packed is not None
                and qkv_packed.is_contiguous()
                and qkv_packed.data_ptr() % 16 == 0
                and out.is_contiguous()
                and out.data_ptr() % 16 == 0
            ):
                bm, bn, warps, stages = 32, 32, 1, 3
                qkv_2d = qkv_packed.view(rows, 3 * heads * dim)
                out_2d = out.view(rows, heads * dim)
                q_d64 = _TensorDescriptor.from_tensor(qkv_2d, [bm, D0])
                kv_d64 = _TensorDescriptor.from_tensor(qkv_2d, [bn, D0])
                o_d64 = _TensorDescriptor.from_tensor(out_2d, [bm, D0])
                q_d32 = _TensorDescriptor.from_tensor(qkv_2d, [bm, D1]) if D1 > 0 else q_d64
                kv_d32 = _TensorDescriptor.from_tensor(qkv_2d, [bn, D1]) if D1 > 0 else kv_d64
                o_d32 = _TensorDescriptor.from_tensor(out_2d, [bm, D1]) if D1 > 0 else o_d64
                _tiled_self_attention_tma[(triton.cdiv(rows, bm) * heads,)](
                    q_d64, q_d32, kv_d64, kv_d32, o_d64, o_d32, rows,
                    HEADS=int(heads), SQ=int(query_streams), W=int(window),
                    D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn,
                    NUM_STAGES=stages, PRE_SCALED=bool(q_prescaled),
                    num_warps=warps, num_stages=stages,
                )
                return out
            bm, bn, warps, stages = 64, 32, 4, 3
            _tiled_self_attention[(triton.cdiv(rows, bm) * heads,)](
                query, keys, values, out, rows,
                query.stride(0), query.stride(1), keys.stride(0), keys.stride(1),
                values.stride(0), values.stride(1), out.stride(0), out.stride(1),
                HEADS=int(heads), SQ=int(query_streams), W=int(window), D0=D0, D1=D1,
                BLOCK_M=bm, BLOCK_N=bn, PRE_SCALED=bool(q_prescaled),
                num_warps=warps, num_stages=stages,
            )
        else:
            if (
                use_tma
                and kv_packed is not None
                and query.is_contiguous()
                and kv_packed.is_contiguous()
                and out.is_contiguous()
                and query.data_ptr() % 16 == 0
                and kv_packed.data_ptr() % 16 == 0
                and out.data_ptr() % 16 == 0
            ):
                bm, bn, warps, stages = 32, 32, 1, 3
                q_2d = query.view(rows, heads * dim)
                kv_2d = kv_packed.view(keys.shape[0], 2 * heads * dim)
                out_2d = out.view(rows, heads * dim)
                q_d64 = _TensorDescriptor.from_tensor(q_2d, [bm, D0])
                kv_d64 = _TensorDescriptor.from_tensor(kv_2d, [bn, D0])
                o_d64 = _TensorDescriptor.from_tensor(out_2d, [bm, D0])
                q_d32 = _TensorDescriptor.from_tensor(q_2d, [bm, D1]) if D1 > 0 else q_d64
                kv_d32 = _TensorDescriptor.from_tensor(kv_2d, [bn, D1]) if D1 > 0 else kv_d64
                o_d32 = _TensorDescriptor.from_tensor(out_2d, [bm, D1]) if D1 > 0 else o_d64
                _tiled_cross_attention_tma[(triton.cdiv(rows, bm) * heads,)](
                    q_d64, q_d32, kv_d64, kv_d32, o_d64, o_d32, first, last, rows, int(key_streams),
                    HEADS=int(heads), SQ=int(query_streams),
                    D0=D0, D1=D1, BLOCK_M=bm, BLOCK_N=bn,
                    NUM_STAGES=stages, PRE_SCALED=bool(q_prescaled),
                    num_warps=warps, num_stages=stages,
                )
                return out
            rows_bucket = 1 if rows < 65536 else 2
            grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]) * heads,)  # noqa: E731
            _tiled_window_attention[grid](query, keys, values, out, first, last, rows, int(query_streams), int(key_streams), rows_bucket,
                                          query.stride(0), query.stride(1), keys.stride(0), keys.stride(1), values.stride(0), values.stride(1),
                                          out.stride(0), out.stride(1), HEADS=int(heads), D0=D0, D1=D1, PRE_SCALED=bool(q_prescaled))
    return out


def tiled_reference(query, keys, values, first, last, query_streams: int, key_streams: int, block_m: int = 128, block_n: int = 64):
    """The kernel's algorithm in PyTorch (tile key unions, block-wise online softmax, empty-row guards): CPU and tests."""

    rows, heads, dim = query.shape
    first, last = first.long().cpu(), last.long().cpu()
    out = query.new_zeros(rows, heads, values.shape[-1])
    for begin in range(0, rows, block_m):
        m = torch.arange(begin, min(begin + block_m, rows))
        token = m // query_streams
        lo = first[token] * key_streams
        hi = torch.where(last[token] >= first[token], (last[token] + 1) * key_streams, lo)
        live = hi > lo
        if not live.any():
            continue
        kv_lo, kv_hi = int(lo[live].min()), int(hi.max())
        q = query[m].transpose(0, 1)  # [heads, block, dim]
        m_i = q.new_full((heads, len(m)), float("-inf"))
        l_i = q.new_zeros(heads, len(m))
        acc = q.new_zeros(heads, len(m), values.shape[-1])
        for start in range(kv_lo, kv_hi, block_n):
            n = torch.arange(start, min(start + block_n, kv_hi))
            s = (q @ keys[n].permute(1, 2, 0)) * LOG2E
            allowed = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
            s = s.masked_fill(~allowed, float("-inf"))
            m_new = torch.maximum(m_i, s.amax(-1))
            m_use = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
            p = torch.exp2(s - m_use[..., None])
            alpha = torch.exp2(m_i - m_use)
            l_i = l_i * alpha + p.sum(-1)
            acc = acc * alpha[..., None] + p.to(values.dtype) @ values[n].transpose(0, 1)
            m_i = m_new
        inv = torch.where(l_i > 0, 1.0 / l_i, torch.zeros_like(l_i))
        out[m] = (acc * inv[..., None]).transpose(0, 1).to(out.dtype)
    return out


@torch.library.custom_op("unified_fast::gemm_gelu", mutates_args=())
def _gemm_gelu_op(a: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
    if a.is_cuda and a.dtype == torch.bfloat16 and b_t.dtype == torch.bfloat16:
        from speculative_encoding.translator._cuda_ops import get_ops

        ops = get_ops()
        if ops is not None:
            return ops.cublaslt_gemm_gelu(a.contiguous(), b_t.contiguous())
    return F.gelu(F.linear(a, b_t))


@_gemm_gelu_op.register_fake
def _(a, b_t):
    return a.new_empty((a.shape[0], b_t.shape[0]))


def _dense_ffn(module, z):
    """``RoutedFeedForward``'s always-on dense branch (``self.down(F.gelu(self.up(z)))`` in its
    forward)."""

    if _LEVEL >= 6 and z.is_cuda and z.dtype == torch.bfloat16 and module.up.bias is None:
        return module.down(_gemm_gelu_op(z, module.up.weight.to(z.dtype)))
    return module.down(F.gelu(module.up(z)))


KEY_BLOCK = 64  # CUTLASS memory-efficient forward, head dim <= 64: 64 keys per block
MAX_SEQUENCES = 65535  # grid z limit: one sequence per query token
_EAGER_ATTENTION = M.window_attention
_EAGER_PLAN_INIT = M.WindowPlan.__init__
_EAGER_MOE = M.RoutedFeedForward.forward
_EAGER_HEAD = M.UnifiedHead.forward
_EAGER_BLOCK = M.UnifiedBlock.forward
_EAGER_ENCODER = M.UnifiedEncoder.forward
_EAGER_DECODER = M.UnifiedDecoder.forward
_EAGER_HEAD_START = M.UnifiedHead.start
_EAGER_ROPE_TABLES = M.rope_tables
_COMPILED: dict = {}
_LEVEL = 0
# Opt-in (levels >= 5): the tiled window attention below instead of FlashAttention-2
# with one sequence per token.
_TILED = settings.current().tiled_attention


@torch.library.custom_op("unified_fast::window_attention", mutates_args=())
def _window_op(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, query_starts: torch.Tensor,
    key_starts: torch.Tensor, key_lengths: torch.Tensor, bias: torch.Tensor,
) -> torch.Tensor:
    """``query`` ``[rows, heads, dim]``; ``keys``/``values`` ``[key_rows, heads, dim]``; one
    sequence per query token; ``bias`` ``[>= sequences, mask_width]`` holds each sequence's
    additive mask from its key start."""

    sequences, width = key_lengths.numel(), bias.shape[1]
    rows, heads, _ = query.shape
    if query.is_cuda:
        # Zero head/row strides: one mask vector per sequence (the kernel offsets the bias by
        # sequence, not key start).
        view = bias.as_strided((1, heads, rows, keys.shape[0]), (width, 0, 0, 1))
        out = torch.ops.aten._efficient_attention_forward.default(
            query[None], keys[None], values[None], view, query_starts, key_starts,
            rows // sequences, width, 0.0, 0, False,
            scale=1.0, seqlen_k=key_lengths, window_size=None)[0]
        return out[0]
    # CPU: the same intervals and masks, gathered (tests).
    columns = torch.arange(width)
    index = (key_starts[:-1, None].long() + columns).clamp(max=keys.shape[0] - 1)
    scores_bias = bias[:sequences].to(query.dtype).masked_fill(
        columns >= key_lengths[:, None], float("-inf"))
    q = query.view(sequences, rows // sequences, heads, -1).transpose(1, 2)
    k, v = keys[index].transpose(1, 2), values[index].transpose(1, 2)
    read = torch.softmax(q @ k.transpose(-1, -2) + scores_bias[:, None, None], dim=-1) @ v
    return read.transpose(1, 2).reshape(rows, heads, -1)


@_window_op.register_fake
def _(query, keys, values, query_starts, key_starts, key_lengths, bias):
    return query.new_empty(*query.shape[:2], values.shape[-1])


@torch.library.custom_op("unified_fast::window_flash", mutates_args=())
def _flash_op(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, query_starts: torch.Tensor,
    key_starts: torch.Tensor, key_lengths: torch.Tensor, width: int,
) -> torch.Tensor:
    """Level 5: FlashAttention-2 varlen, one sequence per query token reading ``key_lengths``
    key rows from ``key_starts`` (``seqused_k``; intervals overlap). No mask: each interval is
    exactly the token's window. Empty sequences are undefined here and zeroed by the caller."""

    sequences = key_lengths.numel()
    rows, heads, _ = query.shape
    if query.is_cuda:
        return torch.ops.aten._flash_attention_forward.default(
            query, keys, values, query_starts, key_starts, rows // sequences, width, 0.0, False,
            False, scale=1.0, seqused_k=key_lengths)[0]
    columns = torch.arange(width)
    index = (key_starts[:-1, None].long() + columns).clamp(max=keys.shape[0] - 1)
    bias = torch.zeros(sequences, width, dtype=query.dtype).masked_fill(
        columns >= key_lengths[:, None], float("-inf"))
    q = query.view(sequences, rows // sequences, heads, -1).transpose(1, 2)
    k, v = keys[index].transpose(1, 2), values[index].transpose(1, 2)
    read = torch.softmax(q @ k.transpose(-1, -2) + bias[:, None, None], dim=-1).nan_to_num() @ v
    return read.transpose(1, 2).reshape(rows, heads, -1)


@_flash_op.register_fake
def _(query, keys, values, query_starts, key_starts, key_lengths, width):
    return query.new_empty(*query.shape[:2], values.shape[-1])


@torch.library.custom_op("unified_fast::window_tiled", mutates_args=())
def _tiled_op(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, first: torch.Tensor,
    last: torch.Tensor, query_streams: int, key_streams: int,
    strided: bool = False, window: int = 8,
) -> torch.Tensor:
    """``PMT_FAST_TILED_ATTENTION``: query row ``r`` (token ``r // query_streams``) reads key
    rows ``[first, last + 1)`` tokens times ``key_streams``; tiles of consecutive query rows
    walk the union of their windows (the tiled kernel below)."""

    if query.is_cuda:
        return tiled_window_attention(
            query, keys, values, first, last, query_streams, key_streams,
            strided=strided, window=window)
    return tiled_reference(
        query, keys, values, first, last, query_streams, key_streams)


@_tiled_op.register_fake
def _(query, keys, values, first, last, query_streams, key_streams, strided=False, window=8):
    return query.new_empty(*query.shape[:2], values.shape[-1])


def set_tiled_attention(enabled: bool) -> None:
    """Switch the tiled window attention on or off for levels >= 5 (resets compiled code and
    graphs)."""

    global _TILED
    if bool(enabled) != _TILED:
        _TILED = bool(enabled)
        _reset_compiled()


def native_metadata(
    last: torch.Tensor, *, key_tokens: int, window: int, query_streams: int, key_streams: int,
    chunk: int, device,
):
    """Packed-sequence metadata for ``WindowPlan(last, ...)``, aligned to the eager plan's
    key-block grid."""

    tokens, W, Sk = int(last.numel()), int(window), int(key_streams)
    if not tokens or tokens > MAX_SEQUENCES:
        return None
    last = torch.as_tensor(last, dtype=torch.long).to(device)
    chunks = max(2, tokens // chunk + 1)
    # Eager chunk c reads key tokens from min(last over the chunk, padding rows = last[-1]) -
    # (W - 1); in the front-padded key rows (W tokens) that start is >= 0.
    padded = torch.cat([last, last[-1:].expand(chunks * chunk - tokens)])
    anchor = (
        (padded.view(chunks, chunk).min(dim=1).values + 1).repeat_interleave(chunk)[:tokens] * Sk)
    key_rows = (int(key_tokens) + W) * Sk
    # An empty row (last = -1) reads one zero-padded token; its output is zeroed by plan.keep.
    lower = ((last - W + 1).clamp(min=0) + W) * Sk
    lower = torch.where(last < 0, (W - 1) * Sk, lower)
    upper = (last + 1 + W) * Sk
    begin = anchor + torch.div(lower - anchor, KEY_BLOCK, rounding_mode="floor") * KEY_BLOCK
    used = upper - begin
    width = -(-(W * Sk + KEY_BLOCK - 1) // KEY_BLOCK) * KEY_BLOCK
    # The bias tensor also backs a [key_rows]-wide view, so it holds at least key_rows elements.
    columns = torch.arange(width, device=device)
    allowed = (columns >= (lower - begin)[:, None]) & (columns < used[:, None])
    bias = torch.zeros(max(tokens, -(-key_rows // width)), width, device=device)
    bias[:tokens].masked_fill_(~allowed, float("-inf"))
    int32 = dict(device=device, dtype=torch.int32)
    # Level 5 (flash): each query token's exact key rows in the unpadded keys, no mask (empty
    # rows: length 0).
    first = (last - W + 1).clamp(min=0)
    return SimpleNamespace(
        token_first=first.to(torch.int32), token_last=last.to(torch.int32),
        query_starts=torch.arange(tokens + 1, **int32) * int(query_streams),
        key_starts=torch.cat([begin, begin.new_full((1,), key_rows)]).to(torch.int32),
        key_lengths=used.to(torch.int32), bias=bias, pad=W,
        flash_starts=torch.cat(
            [first * Sk, first.new_full((1,), int(key_tokens) * Sk)]).to(torch.int32),
        flash_lengths=((last + 1 - first).clamp(min=0) * Sk).to(torch.int32), flash_width=W * Sk)


def window_attention(query, keys, values, plan):
    """Drop-in for ``attention.window_attention``: the native packed path when ``plan`` has
    metadata, else eager."""

    native = getattr(plan, "native", None)
    if native is None or torch.is_grad_enabled():
        if getattr(plan, "mask", None) is None and native is not None:
            last_cpu = torch.arange(plan.tokens) if plan.strided else native.token_last.cpu()
            _EAGER_PLAN_INIT(
                plan, last_cpu, key_tokens=plan.key_tokens, window=plan.window,
                query_streams=plan.query_streams, key_streams=plan.key_streams,
                chunk=plan.chunk, strided=plan.strided, device=query.device)
        return _EAGER_ATTENTION(query, keys, values, plan)
    read = _native_read(query, keys, values, plan)
    if read is None:
        if getattr(plan, "mask", None) is None:
            last_cpu = torch.arange(plan.tokens) if plan.strided else native.token_last.cpu()
            _EAGER_PLAN_INIT(
                plan, last_cpu, key_tokens=plan.key_tokens, window=plan.window,
                query_streams=plan.query_streams, key_streams=plan.key_streams,
                chunk=plan.chunk, strided=plan.strided, device=query.device)
        return _EAGER_ATTENTION(query, keys, values, plan)
    if plan.strided or getattr(native, "tiled_zeroed", False):
        return read
    return torch.where(plan.keep[:, None], read, torch.zeros_like(read))


def _native_read(query, keys, values, plan):
    """The native kernel's ``[rows, heads * dim]`` read, before empty rows are zeroed
    (``None``: not applicable)."""

    native = plan.native
    if query.is_cuda:
        # The eager SDPA casts its inputs to the autocast dtype (the normalized query/keys are
        # FP32 there): same cast.
        dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda")
            else query.dtype)
        if dtype != torch.bfloat16:
            return None
        query, keys, values = query.to(dtype), keys.to(dtype), values.to(dtype)
    T, Sq, H, D = query.shape
    if _LEVEL >= 5 and _TILED and (not query.is_cuda or _tiled_supported(D)):
        return _tiled_op(
            query.reshape(T * Sq, H, D), keys.flatten(0, 1), values.flatten(0, 1),
            native.token_first, native.token_last, Sq, keys.shape[1],
            bool(plan.strided), int(plan.window)).flatten(1)
    if _LEVEL >= 5:
        return _flash_op(
            query.reshape(T * Sq, H, D), keys.flatten(0, 1), values.flatten(0, 1),
            native.query_starts, native.flash_starts, native.flash_lengths,
            native.flash_width).flatten(1)
    front = (0, 0, 0, 0, 0, 0, native.pad, 0)
    return _window_op(
        query.reshape(T * Sq, H, D), F.pad(keys, front).flatten(0, 1),
        F.pad(values, front).flatten(0, 1), native.query_starts, native.key_starts,
        native.key_lengths, native.bias.to(query.dtype)).flatten(1)


def _tiled_supported(dim: int) -> bool:
    return triton is not None and head_split(dim) is not None


def _plan_init(
    self, last, *, key_tokens, window, query_streams, key_streams, chunk=M.ATTENTION_CHUNK,
    strided=False, device=None,
):
    if (
        not torch.is_grad_enabled()
        and _LEVEL >= 5
        and device is not None
        and torch.device(device).type == "cuda"
    ):
        W, Sq, Sk = int(window), int(query_streams), int(key_streams)
        if _TILED and strided:
            tokens = int(last.numel()) if torch.is_tensor(last) else len(last)
            if tokens and tokens <= MAX_SEQUENCES:
                self.tokens, self.key_tokens = tokens, int(key_tokens)
                self.window, self.query_streams, self.key_streams = W, Sq, Sk
                self.strided, self.chunk = True, max(1, int(chunk))
                self.chunks = self.span = 0
                self.mask = self.index = self.keep = None
                empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
                self.native = SimpleNamespace(token_first=empty_i32, token_last=empty_i32, tiled_zeroed=True)
                return
        last_t = torch.as_tensor(last, dtype=torch.int32, device=device)
        tokens = int(last_t.numel())
        if tokens and tokens <= MAX_SEQUENCES:
            self.tokens, self.key_tokens = tokens, int(key_tokens)
            self.window, self.query_streams, self.key_streams = W, Sq, Sk
            self.strided, self.chunk = bool(strided), max(1, int(chunk))
            self.chunks = self.span = 0
            self.mask = self.index = None
            first = (last_t - (W - 1)).clamp(min=0)
            if _TILED:
                self.keep = None
                self.native = SimpleNamespace(
                    token_first=first, token_last=last_t, tiled_zeroed=True,
                )
            else:
                int32 = dict(device=device, dtype=torch.int32)
                self.keep = (last_t >= 0).repeat_interleave(Sq)
                self.native = SimpleNamespace(
                    token_first=first, token_last=last_t, tiled_zeroed=False,
                    query_starts=torch.arange(tokens + 1, **int32) * Sq,
                    flash_starts=torch.cat(
                        [first * Sk, first.new_full((1,), int(key_tokens) * Sk)]).to(torch.int32),
                    flash_lengths=((last_t + 1 - first).clamp(min=0) * Sk).to(torch.int32),
                    flash_width=W * Sk,
                )
            return
    _EAGER_PLAN_INIT(
        self, last, key_tokens=key_tokens, window=window, query_streams=query_streams,
        key_streams=key_streams, chunk=chunk, strided=strided, device=device)
    self.native = None
    if not torch.is_grad_enabled():
        self.native = native_metadata(
            torch.as_tensor(last).cpu(), key_tokens=key_tokens, window=window,
            query_streams=query_streams, key_streams=key_streams, chunk=self.chunk, device=device)


def _top2(scores):
    """``scores.topk(2).indices`` as two arg-maxes, which Inductor fuses with the softmax
    (``topk`` is a separate sort kernel). Same indices in the same order (ties aside, which
    ``topk`` leaves unspecified)."""

    first = scores.argmax(dim=-1, keepdim=True)
    others = scores.masked_fill(
        torch.arange(scores.shape[-1], device=scores.device) == first, float("-inf"))
    return torch.cat([first, others.argmax(dim=-1, keepdim=True)], dim=-1)


def _routes(ffn, content, shift, tokens, fused=False):
    """``z`` and the top-2 routes of ``RoutedFeedForward.forward`` (same math), without its
    training statistics."""

    z = content + repeat_layers(shift.to(content.dtype), tokens)
    shift_logits = ffn.state_router(unit_rms(shift).to(ffn.state_router.weight.dtype)).float()
    logits = ffn.router(content).float() + repeat_layers(shift_logits, tokens)
    probabilities = logits.softmax(dim=-1)
    scores = logits + ffn.selection_bias.float()
    chosen = _top2(scores) if fused else scores.topk(2, dim=-1).indices
    picked = probabilities.gather(-1, chosen)
    return z, chosen, picked / picked.sum(dim=-1, keepdim=True)


def _expert_weights(ffn, dtype):
    """``ffn``'s expert and dense FFN weights in ``dtype``, contiguous, cast once (static at inference).
    Keyed by the parameters' identity and version, so a token-parallel replica (a deep copy)
    never reuses the original's device copies."""

    versions = (
        id(ffn.expert_up), ffn.expert_up._version, id(ffn.expert_down), ffn.expert_down._version,
        id(ffn.up.weight), ffn.up.weight._version, id(ffn.down.weight), ffn.down.weight._version,
        dtype)
    if ffn.__dict__.get("_fast_weights_version") != versions:
        up = ffn.expert_up.detach().to(dtype).contiguous()
        down = ffn.expert_down.detach().to(dtype).contiguous()
        up_t = up.transpose(1, 2).contiguous()
        down_t = down.transpose(1, 2).contiguous()
        dense_up = ffn.up.weight.detach().to(dtype).contiguous()
        dense_dn = ffn.down.weight.detach().to(dtype).contiguous()
        ffn.__dict__["_fast_weights"] = (up, down, up_t, down_t, dense_up, dense_dn)
        ffn.__dict__["_fast_weights_version"] = versions
    return ffn.__dict__["_fast_weights"]


@torch.library.custom_op("unified_fast::top2_experts_dense", mutates_args=())
def _experts_dense_op(
    z: torch.Tensor, up: torch.Tensor, down: torch.Tensor, up_t: torch.Tensor, down_t: torch.Tensor,
    chosen: torch.Tensor, weights: torch.Tensor, dense_up_w: torch.Tensor, dense_dn_w: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    from speculative_encoding.translator.kernels import top2_experts_with_dense

    return top2_experts_with_dense(z, up, down, up_t, down_t, chosen, weights, dense_up_w, dense_dn_w, residual=residual)


@_experts_dense_op.register_fake
def _(z, up, down, up_t, down_t, chosen, weights, dense_up_w, dense_dn_w, residual=None):
    return z.new_empty(z.shape)


@torch.library.custom_op("unified_fast::top2_experts", mutates_args=())
def _experts_op(
    z: torch.Tensor, up: torch.Tensor, down: torch.Tensor, chosen: torch.Tensor,
    weights: torch.Tensor, dense: torch.Tensor, tuned: bool = False,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[residual + ] dense + sum_k w_k * gelu(z @ up[e_k]) @ down[e_k]``: the grouped experts on
    CUDA (BF16; ``tuned``: the level-6 launch), the eager ``RoutedFeedForward``
    dispatch on CPU (tests)."""

    if z.is_cuda:
        from speculative_encoding.translator.kernels import top2_experts

        return top2_experts(z, up, down, chosen, weights, dense.contiguous(), tuned, residual=residual)
    flat = chosen.reshape(-1)
    order = torch.argsort(flat, stable=True)
    rows = order // chosen.shape[-1]
    parts = z.index_select(0, rows).split(torch.bincount(flat, minlength=up.shape[0]).tolist())
    outputs = torch.cat(
        [F.gelu(part @ u) @ d for part, u, d in zip(parts, up.unbind(0), down.unbind(0))])
    scaled = outputs * weights.reshape(-1).index_select(0, order)[:, None].to(outputs.dtype)
    out = dense + torch.zeros_like(dense).index_add(0, rows, scaled)
    return out if residual is None else residual + out


@_experts_op.register_fake
def _(z, up, down, chosen, weights, dense, tuned=False, residual=None):
    return dense.new_empty(dense.shape)


def moe_forward(self, content, shift, tokens):
    """No-grad ``RoutedFeedForward.forward`` without the host sync: same routing math, then the
    grouped Triton experts (device-side counted dispatch, GELU by exact BF16 lookup,
    eager-order BF16 combine). The expert GEMMs accumulate in a different order than cuBLAS, so
    outputs are near-exact, not bitwise. The routing balance (``last_balance``) is a training
    diagnostic and is not computed."""

    if (
        torch.is_grad_enabled() or not content.is_cuda or self.top_k != 2
        or content.dtype != torch.bfloat16
    ):
        return _EAGER_MOE(self, content, shift, tokens)
    from speculative_encoding.translator.kernels import top2_experts

    z, chosen, weights = _routes(self, content, shift, tokens)
    self.last_balance = None
    up, down, up_t, down_t, dense_up, dense_dn = _expert_weights(self, z.dtype)
    if _HAS_CUDA_OPS and _LEVEL >= 6 and self.up.bias is None and self.down.bias is None:
        from speculative_encoding.translator.kernels import top2_experts_with_dense

        return top2_experts_with_dense(z, up, down, up_t, down_t, chosen, weights, dense_up, dense_dn)
    return top2_experts(z, up, down, chosen, weights, _dense_ffn(self, z), _LEVEL >= 6)


def _rope(x, cos, sin):
    """``attention.rope`` (the same products and sums per element) without its unbind + stack,
    whose Inductor lowering loads every element four times under masks: each element reads
    itself and its pair partner (a flip within the pair), and the parity picks the even
    (``e * cos - o * sin``) or odd (``e * sin + o * cos``) formula."""

    cos, sin = cos.to(x.dtype)[:, None, None, :, None], sin.to(x.dtype)[:, None, None, :, None]
    pairs = x.unflatten(-1, (-1, 2))
    partner = pairs.flip(-1)
    first = torch.arange(2, device=x.device) == 0
    return torch.where(first, pairs * cos - partner * sin, partner * sin + pairs * cos).flatten(-2)


@torch.library.custom_op("unified_fast::qknorm_rope_inplace", mutates_args=("buf",))
def _qknorm_rope_inplace_op(
    buf: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, logit_scale: torch.Tensor,
    streams: int, num_heads: int, head_dim: int, kind: int,
) -> None:
    from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

    ops = get_ops()
    ops.qknorm_rope_inplace_bf16(
        buf, cos.contiguous(), sin.contiguous(), logit_scale.float().contiguous(),
        streams, num_heads, head_dim, kind, pdl_enabled(buf.device),
    )


@_qknorm_rope_inplace_op.register_fake
def _(buf, cos, sin, logit_scale, streams, num_heads, head_dim, kind):
    return None


_HAS_CUDA_OPS = False


def _use_cuda_qknorm(x: torch.Tensor, head: int) -> bool:
    return _HAS_CUDA_OPS and _LEVEL >= 6 and x.is_cuda and x.dtype == torch.bfloat16 and head <= 128 and head % 2 == 0


def _self_attention(attention, x, *, tokens, plan, rope_table):
    """``SelfAttention.forward`` with fused in-place CUDA QK-norm + RoPE or ``_rope``."""

    head = x.shape[-1] // attention.heads
    qkv = attention.qkv(x)
    streams = x.shape[0] // tokens
    if _use_cuda_qknorm(qkv, head) and qkv.is_contiguous():
        _qknorm_rope_inplace_op(
            qkv, rope_table[0], rope_table[1], attention.logit_scale,
            streams, attention.heads, head, 0,
        )
        query, key, value = qkv.view(tokens, streams, 3, attention.heads, head).unbind(2)
        return attention.out(M.window_attention(query, key, value, plan))
    query, key, value = qkv.view(
        tokens, -1, 3, attention.heads, head).unbind(2)
    query = (
        _rope(F.normalize(query, dim=-1), *rope_table)
        * attention.logit_scale.exp().to(x.dtype)[:, None])
    key = _rope(F.normalize(key, dim=-1), *rope_table)
    return attention.out(M.window_attention(query, key, value, plan))


def _glue_self_half(block, x, self_shift, layout):
    """``model._self_half`` with ``_self_attention``."""

    tokens = layout.tokens
    x = x + _self_attention(
        block.self_attn, block.norm_self(x) + repeat_layers(self_shift, tokens).to(x.dtype),
        tokens=tokens, plan=layout.self_plan, rope_table=layout.rope)
    return x, block.norm_ffn(x)


def _cross_attention(attention, x, memory, *, tokens, plan, rope_table, memory_rope_table):
    """``CrossAttention.forward`` (same math) with fused in-place CUDA QK-norm + RoPE."""

    head = x.shape[-1] // attention.heads
    q_raw = attention.query(x)
    kv_raw = attention.memory_kv(attention.memory_norm(memory))
    if _use_cuda_qknorm(q_raw, head) and q_raw.is_contiguous() and kv_raw.is_contiguous():
        q_streams = x.shape[0] // tokens
        k_streams = memory.shape[1]
        _qknorm_rope_inplace_op(
            q_raw, rope_table[0], rope_table[1], attention.logit_scale,
            q_streams, attention.heads, head, 1,
        )
        _qknorm_rope_inplace_op(
            kv_raw, memory_rope_table[0], memory_rope_table[1], memory_rope_table[0],
            k_streams, attention.heads, head, 2,
        )
        query = q_raw.view(tokens, q_streams, attention.heads, head)
        key, value = kv_raw.view(*memory.shape[:2], 2, attention.heads, head).unbind(2)
    else:
        query = _rope(
            F.normalize(q_raw.view(tokens, -1, attention.heads, head), dim=-1),
            *rope_table)
        query = query * attention.logit_scale.exp().to(x.dtype)[:, None]
        key, value = kv_raw.view(
            *memory.shape[:2], 2, attention.heads, head).unbind(2)
        key = _rope(F.normalize(key, dim=-1), *memory_rope_table)
    read = None if plan.native is None else _native_read(query, key, value, plan)
    if read is None:
        return attention.out(_EAGER_ATTENTION(query, key, value, plan))
    out = attention.out(read)
    if plan.strided or getattr(plan.native, "tiled_zeroed", False):
        return out
    return torch.where(plan.keep[:, None], out, torch.zeros_like(out))


def _glue_attention_half(block, x, self_shift, cross_shift, source, layout):
    """``model._attention_half`` with ``_self_attention`` and ``_cross_attention``."""

    tokens = layout.tokens
    x = x + _self_attention(
        block.self_attn, block.norm_self(x) + repeat_layers(self_shift, tokens).to(x.dtype),
        tokens=tokens, plan=layout.self_plan, rope_table=layout.rope)
    query = block.norm_cross(x) + repeat_layers(cross_shift, tokens).to(x.dtype)
    x = x + _cross_attention(
        block.cross_attn, query, source, tokens=tokens, plan=layout.cross_plan,
        rope_table=layout.rope, memory_rope_table=layout.memory_rope)
    return x, block.norm_ffn(x)


def _block_body(block, x, state, layout, memory, memory_state, up, down, up_t, down_t, dense_up, dense_dn):
    """One whole ``UnifiedBlock.forward`` (no grad, top-2): compiled at level 4 with the window
    attention and the grouped experts as opaque custom ops, so every norm, state map, residual
    and routing step around them fuses."""

    if memory is None:
        x, content = (_glue_self_half if _GLUE else M._self_half)(
            block, x, block.self_state_map(state), layout)
    else:
        source = memory + block.memory_state_map(memory_state)[None]
        self_shift = None if block.self_state_map is None else block.self_state_map(state)
        half = _glue_attention_half if _GLUE else M._attention_half
        x, content = half(block, x, self_shift, block.cross_state_map(state), source, layout)
    z, chosen, weights = _routes(
        block.ffn, content, block.ffn_state_map(state), layout.tokens, fused=True)
    if _HAS_CUDA_OPS and _LEVEL >= 6 and x.is_cuda and x.dtype == torch.bfloat16 and block.ffn.up.bias is None and block.ffn.down.bias is None:
        return _experts_dense_op(z, up, down, up_t, down_t, chosen, weights, dense_up, dense_dn, x)
    return _experts_op(z, up, down, chosen, weights, _dense_ffn(block.ffn, z), _LEVEL >= 6, x)


def block_forward(self, x, *, state, layout, memory=None, memory_state=None):
    """Level 4 ``UnifiedBlock.forward``: ``_block_body``, compiled when the block is
    (``block.compiled``). Gradients, top-k other than 2, or non-BF16 CUDA rows (the FP32
    reference) run the eager block."""

    if (
        torch.is_grad_enabled() or self.ffn.top_k != 2
        or (x.is_cuda and x.dtype != torch.bfloat16)
    ):
        return _EAGER_BLOCK(
            self, x, state=state, layout=layout, memory=memory, memory_state=memory_state)
    if memory is not None and (
        not self.memory or layout.cross_plan is None or memory_state is None
    ):
        raise ValueError("decoder memory requires positions, limits and source state")
    self.ffn.last_balance = None
    up, down, up_t, down_t, dense_up, dense_dn = _expert_weights(self.ffn, x.dtype)
    body = M._compiled(_block_body) if self.compiled else _block_body
    return (
        body(self, x, state, layout, memory, memory_state, up, down, up_t, down_t, dense_up, dense_dn),
        x.new_zeros((), dtype=torch.float32))


def _encoder_input(rows, gains, maps):
    """``UnifiedEncoder.forward``'s input norm and per-stream projection (same explicit casts)."""

    scale = torch.rsqrt(rows.float().square().mean(-1, keepdim=True) + 1e-6).to(rows.dtype)
    return torch.bmm(
        (rows * scale * gains.to(rows.dtype).unsqueeze(0)).transpose(0, 1), maps.to(rows.dtype)
    ).transpose(0, 1)


def _block_fast_cache(block, state, memory_state, dtype):
    key = (
        id(state), state._version,
        None if memory_state is None else id(memory_state),
        None if memory_state is None else memory_state._version,
        dtype,
        tuple(p._version for p in block.parameters()),
    )
    if block.__dict__.get("_fast_block_key") == key:
        return block.__dict__["_fast_block_cache"]
    ffn = block.ffn
    up, down, up_t, down_t, dense_up, dense_dn = _expert_weights(ffn, dtype)
    self_shift = block.self_state_map(state).detach().to(dtype).contiguous()
    ffn_shift = block.ffn_state_map(state).detach().to(dtype).contiguous()
    shift_logits = ffn.state_router(unit_rms(ffn_shift).to(ffn.state_router.weight.dtype)).detach().float().contiguous()
    c = {
        "norm_self_w": block.norm_self.weight.detach().to(dtype).contiguous(),
        "norm_self_eps": float(block.norm_self.eps),
        "self_shift": self_shift,
        "self_qkv_w": block.self_attn.qkv.weight.detach().to(dtype).contiguous(),
        "self_out_w": block.self_attn.out.weight.detach().to(dtype).contiguous(),
        "self_qkv_wt": block.self_attn.qkv.weight.detach().to(dtype).contiguous().t(),
        "self_out_wt": block.self_attn.out.weight.detach().to(dtype).contiguous().t(),
        "self_scale": (block.self_attn.logit_scale.detach().float() + _LN_LOG2E).contiguous(),
        "self_heads": int(block.self_attn.heads),
        "norm_ffn_w": block.norm_ffn.weight.detach().to(dtype).contiguous(),
        "norm_ffn_eps": float(block.norm_ffn.eps),
        "ffn_shift": ffn_shift,
        "router_w": ffn.router.weight.detach().to(dtype).contiguous(),
        "shift_logits": shift_logits,
        "sel_bias": ffn.selection_bias.detach().float().contiguous(),
        "up": up, "down": down, "up_t": up_t, "down_t": down_t,
        "dense_up": dense_up, "dense_dn": dense_dn, "dense_dn_t": dense_dn.t(),
        "experts": int(ffn.experts),
    }
    if memory_state is not None:
        c.update({
            "norm_cross_w": block.norm_cross.weight.detach().to(dtype).contiguous(),
            "norm_cross_eps": float(block.norm_cross.eps),
            "cross_shift": block.cross_state_map(state).detach().to(dtype).contiguous(),
            "cross_q_w": block.cross_attn.query.weight.detach().to(dtype).contiguous(),
            "cross_out_w": block.cross_attn.out.weight.detach().to(dtype).contiguous(),
            "cross_mkv_w": block.cross_attn.memory_kv.weight.detach().to(dtype).contiguous(),
            "cross_q_wt": block.cross_attn.query.weight.detach().to(dtype).contiguous().t(),
            "cross_out_wt": block.cross_attn.out.weight.detach().to(dtype).contiguous().t(),
            "cross_scale": (block.cross_attn.logit_scale.detach().float() + _LN_LOG2E).contiguous(),
            "cross_heads": int(block.cross_attn.heads),
            "mem_shift": block.memory_state_map(memory_state).detach().to(dtype).contiguous(),
            "mem_norm_w": block.cross_attn.memory_norm.weight.detach().to(dtype).contiguous(),
            "mem_norm_eps": float(block.cross_attn.memory_norm.eps),
            "cross_mkv_wt": block.cross_attn.memory_kv.weight.detach().to(dtype).contiguous().t(),
        })
    block.__dict__["_fast_block_cache"] = c
    block.__dict__["_fast_block_key"] = key
    return c


def _can_run_fast_blocks(blocks, x, layout, memory=None) -> bool:
    if (
        not _HAS_CUDA_OPS
        or _LEVEL < 6
        or not _TILED
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[-1] != 768
        or layout.self_plan.native is None
    ):
        return False
    if memory is not None:
        if (
            not memory.is_cuda
            or memory.dtype != torch.bfloat16
            or layout.cross_plan is None
            or layout.cross_plan.native is None
        ):
            return False
    for b in blocks:
        if (
            b.ffn.experts != 8
            or b.ffn.top_k != 2
            or b.ffn.up.bias is not None
            or b.ffn.down.bias is not None
            or b.self_attn.heads != 8
        ):
            return False
        if memory is not None and b.cross_attn.heads != 8:
            return False
    return True


def _fast_rope_tables(positions: torch.Tensor, dim: int, theta: float = M.ROPE_THETA):
    if _HAS_CUDA_OPS and _LEVEL >= 6 and positions.is_cuda and positions.dtype == torch.int64:
        from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

        ops = get_ops()
        half = dim // 2
        cos = torch.empty((positions.numel(), half), device=positions.device, dtype=torch.float32)
        sin = torch.empty((positions.numel(), half), device=positions.device, dtype=torch.float32)
        ops.rope_tables_cuda(positions.contiguous(), cos, sin, half, float(theta), pdl_enabled(positions.device))
        return cos, sin
    return _EAGER_ROPE_TABLES(positions, dim, theta)


def _fast_head_start(self, embeds):
    if (
        not torch.is_grad_enabled()
        and _HAS_CUDA_OPS
        and _LEVEL >= 6
        and embeds.is_cuda
        and embeds.dtype == torch.bfloat16
        and embeds.shape[-1] % 8 == 0
    ):
        from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

        ops = get_ops()
        normed = torch.empty_like(embeds)
        ops.rmsnorm_bf16(
            embeds.contiguous(),
            self.embed_norm.weight.detach().to(embeds.dtype).contiguous(),
            normed,
            float(self.embed_norm.eps),
            pdl_enabled(embeds.device),
        )
        start = F.linear(normed, self.embed_proj.weight.detach().to(embeds.dtype))
        return start[:, None, :].expand(-1, self.streams, -1)
    return _EAGER_HEAD_START(self, embeds)


_PRECISION_MODES = ("bf16", "fp8", "nvfp4")
_PRECISION_OVERRIDE: str | None = None


def set_precision(mode: str | None) -> None:
    """Set translator precision mode ('bf16', 'fp8', 'nvfp4', or None to read SPECENC_PRECISION)."""

    global _PRECISION_OVERRIDE
    if mode is None:
        _PRECISION_OVERRIDE = None
        return
    m = str(mode).strip().lower()
    if m not in _PRECISION_MODES:
        raise ValueError(f"precision must be one of {_PRECISION_MODES}, got {mode!r}")
    _PRECISION_OVERRIDE = m


def get_precision() -> str:
    if _PRECISION_OVERRIDE is not None:
        return _PRECISION_OVERRIDE
    m = os.environ.get("SPECENC_PRECISION", "bf16").strip().lower()
    return m if m in _PRECISION_MODES else "bf16"


def _use_fp8(device: torch.device) -> bool:
    if get_precision() != "fp8" or device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


def _use_nvfp4(device: torch.device) -> bool:
    if get_precision() != "nvfp4" or device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


def _use_fp8_kv(device: torch.device) -> bool:
    if get_precision() not in ("fp8", "nvfp4") or device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


def release_bf16_weights_for_nvfp4(translator: torch.nn.Module) -> int:
    from speculative_encoding.translator._nvfp4_runtime import release_bf16_weights_for_nvfp4 as _rel

    return _rel(translator)


_BF16_AUX_TL = threading.local()


def _get_bf16_aux_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    streams = getattr(_BF16_AUX_TL, "streams", None)
    if streams is None:
        streams = {}
        _BF16_AUX_TL.streams = streams
    s = streams.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=device)
        streams[idx] = s
    return s


def _run_fast_blocks(blocks, x, state, layout, memory=None, memory_state=None, start_tok=None):
    device = x.device
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing and _use_nvfp4(device):
        from speculative_encoding.translator._nvfp4_runtime import run_fast_blocks_nvfp4, _nvfp4_supported

        if _nvfp4_supported(device):
            return run_fast_blocks_nvfp4(
                blocks, x, state, layout, memory=memory, memory_state=memory_state, start_tok=start_tok
            )
    if not capturing and _use_fp8(device):
        from speculative_encoding.translator._cuda_ops_fp8 import get_fp8_ops
        from speculative_encoding.translator._fp8_runtime import run_fast_blocks_fp8

        if get_fp8_ops() is not None:
            return run_fast_blocks_fp8(
                blocks, x, state, layout, memory=memory, memory_state=memory_state, start_tok=start_tok
            )
    from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled
    from speculative_encoding.translator.kernels import _host_offs, _use_per_expert_cublaslt, dispatch_metadata_inv

    ops = get_ops()
    device = x.device
    dtype = x.dtype
    use_pdl = pdl_enabled(device)
    rows = layout.tokens * layout.streams
    width = x.shape[-1]
    tokens = layout.tokens
    Sq = layout.streams
    H = 8
    D = width // H
    W = layout.self_plan.window
    cos = layout.rope[0].contiguous()
    sin = layout.rope[1].contiguous()
    self_first = layout.self_plan.native.token_first
    self_last = layout.self_plan.native.token_last

    has_mem = memory is not None
    if has_mem:
        mem_c = memory.contiguous()
        T_src, Sk, _ = mem_c.shape
        mcos = layout.memory_rope[0].contiguous()
        msin = layout.memory_rope[1].contiguous()
        cross_first = layout.cross_plan.native.token_first
        cross_last = layout.cross_plan.native.token_last
        buf_mem_normed = torch.empty((T_src * Sk, width), device=device, dtype=dtype)

    caches = [_block_fast_cache(b, state, memory_state if has_mem else None, dtype) for b in blocks]
    n_blocks = len(caches)
    buf_normed = torch.empty((rows, width), device=device, dtype=dtype)
    if start_tok is not None:
        x = torch.empty((rows, width), device=device, dtype=dtype)
        ops.expand_init_norm_d768_bf16(
            start_tok.contiguous(), caches[0]["norm_self_w"], caches[0]["self_shift"],
            x, buf_normed, caches[0]["norm_self_eps"], Sq, use_pdl,
        )
    else:
        x = x.contiguous().clone()
        ops.residual_rmsnorm_shift_d768_bf16(
            x, x, caches[0]["norm_self_w"], caches[0]["self_shift"],
            buf_normed, buf_normed, caches[0]["norm_self_eps"], Sq, False, False, use_pdl,
        )

    buf_z = torch.empty((rows, width), device=device, dtype=dtype)
    buf_chosen = torch.empty((rows, 2), device=device, dtype=torch.int32)
    buf_weights = torch.empty((rows, 2), device=device, dtype=torch.float32)
    buf_offs = torch.empty((8,), device=device, dtype=torch.int32)
    buf_order = torch.empty((rows * 2,), device=device, dtype=torch.int32)
    buf_inv_order = torch.empty((rows * 2,), device=device, dtype=torch.int32)
    buf_z_sorted = torch.empty((rows * 2, width), device=device, dtype=dtype)
    buf_y_sorted = torch.empty((rows * 2, width), device=device, dtype=dtype)

    buf_qkv = torch.empty((rows, 3 * width), device=device, dtype=dtype)
    buf_out = torch.empty((rows, width), device=device, dtype=dtype)
    buf_attn = torch.empty((rows, H, D), device=device, dtype=dtype)
    dense_ffn_dim = caches[0]["dense_up"].shape[0]
    buf_dense_h = torch.empty((rows, dense_ffn_dim), device=device, dtype=dtype)
    if has_mem:
        buf_q_raw = torch.empty((rows, width), device=device, dtype=dtype)
        buf_kv_raw = torch.empty((T_src * Sk, 2 * width), device=device, dtype=dtype)

    use_per_expert = _use_per_expert_cublaslt(device, rows)
    moe_nstreams = 2
    ev_offs = torch.cuda.Event() if use_per_expert else None
    host_offs = _host_offs(8) if use_per_expert else None
    can_overlap_gather = use_per_expert and not torch.cuda.is_current_stream_capturing()
    main_s = torch.cuda.current_stream(device)
    aux_s = ev_router = ev_gather = None
    if can_overlap_gather:
        aux_s = _get_bf16_aux_stream(device)
        ev_router = torch.cuda.Event()
        ev_gather = torch.cuda.Event()

    for idx, c in enumerate(caches):
        ops.cublaslt_gemm_out(buf_normed, c["self_qkv_w"], buf_qkv)
        ops.qknorm_rope_inplace_bf16(buf_qkv, cos, sin, c["self_scale"], Sq, H, D, 0, use_pdl)
        q_s, k_s, v_s = buf_qkv.view(rows, 3, H, D).unbind(1)
        attn = tiled_window_attention(
            q_s, k_s, v_s, self_first, self_last, Sq, Sq, strided=True, window=W, out=buf_attn,
            q_prescaled=True, qkv_packed=buf_qkv,
        ).flatten(1)
        ops.cublaslt_gemm_out(attn, c["self_out_w"], buf_out)

        if has_mem:
            ops.residual_rmsnorm_shift_d768_bf16(
                x, buf_out, c["norm_cross_w"], c["cross_shift"],
                buf_normed, buf_normed, c["norm_cross_eps"], Sq, True, False, use_pdl,
            )
            ops.cublaslt_gemm_out(buf_normed, c["cross_q_w"], buf_q_raw)
            ops.qknorm_rope_inplace_bf16(buf_q_raw, cos, sin, c["cross_scale"], Sq, H, D, 1, use_pdl)
            ops.preshift_rmsnorm_d768_bf16_v2(
                mem_c, c["mem_shift"], c["mem_norm_w"], buf_mem_normed, c["mem_norm_eps"], Sk, use_pdl
            )
            ops.cublaslt_gemm_out(buf_mem_normed, c["cross_mkv_w"], buf_kv_raw)
            ops.qknorm_rope_inplace_bf16(buf_kv_raw, mcos, msin, mcos, Sk, H, D, 2, use_pdl)
            k_c, v_c = buf_kv_raw.view(T_src * Sk, 2, H, D).unbind(1)
            c_attn = tiled_window_attention(
                buf_q_raw.view(rows, H, D), k_c, v_c, cross_first, cross_last, Sq, Sk,
                strided=False, window=W, out=buf_attn,
                q_prescaled=True, kv_packed=buf_kv_raw,
            ).flatten(1)
            ops.cublaslt_gemm_out(c_attn, c["cross_out_w"], buf_out)
            ops.residual_rmsnorm_shift_router_d768_v2_bf16(
                x, buf_out, c["norm_ffn_w"], c["ffn_shift"],
                c["router_w"], c["shift_logits"], c["sel_bias"],
                buf_z, buf_chosen, buf_weights, c["norm_ffn_eps"], Sq, use_pdl,
            )
        else:
            ops.residual_rmsnorm_shift_router_d768_v2_bf16(
                x, buf_out, c["norm_ffn_w"], c["ffn_shift"],
                c["router_w"], c["shift_logits"], c["sel_bias"],
                buf_z, buf_chosen, buf_weights, c["norm_ffn_eps"], Sq, use_pdl,
            )

        if can_overlap_gather:
            ev_router.record(main_s)
            with torch.cuda.stream(aux_s):
                aux_s.wait_event(ev_router)
                ops.moe_dispatch_e8_cuda(buf_chosen.reshape(-1), buf_offs, buf_order, buf_inv_order, use_pdl)
                host_offs.copy_(buf_offs, non_blocking=True)
                ev_offs.record(aux_s)
                ops.moe_gather_bf16(buf_z, buf_order, buf_z_sorted, 2, use_pdl)
                ev_gather.record(aux_s)
            ops.cublaslt_gemm_gelu_out(buf_z, c["dense_up"], buf_dense_h)
            ops.cublaslt_gemm_out(buf_dense_h, c["dense_dn"], buf_out)
            main_s.wait_event(ev_gather)
            ev_offs.synchronize()
            ops.moe_cublaslt_ffn_bf16(buf_z_sorted, c["up_t"], c["down_t"], buf_y_sorted, host_offs.tolist(), moe_nstreams)
        else:
            ops.moe_dispatch_e8_cuda(buf_chosen.reshape(-1), buf_offs, buf_order, buf_inv_order, use_pdl)
            if use_per_expert:
                host_offs.copy_(buf_offs, non_blocking=True)
                ev_offs.record()
            ops.moe_gather_bf16(buf_z, buf_order, buf_z_sorted, 2, use_pdl)
            ops.cublaslt_gemm_gelu_out(buf_z, c["dense_up"], buf_dense_h)
            ops.cublaslt_gemm_out(buf_dense_h, c["dense_dn"], buf_out)
            if use_per_expert:
                ev_offs.synchronize()
                ops.moe_cublaslt_ffn_bf16(buf_z_sorted, c["up_t"], c["down_t"], buf_y_sorted, host_offs.tolist(), moe_nstreams)
            else:
                h = torch._grouped_mm(buf_z_sorted, c["up"], offs=buf_offs)
                ops.inplace_gelu_bf16(h, use_pdl)
                buf_y_sorted = torch._grouped_mm(h, c["down"], offs=buf_offs)
                del h

        if idx + 1 < n_blocks:
            nc = caches[idx + 1]
            ops.moe_combine_next_norm_d768_bf16(
                buf_y_sorted, buf_inv_order, buf_weights, buf_out, x,
                nc["norm_self_w"], nc["self_shift"], x, buf_normed, nc["norm_self_eps"], Sq, True, use_pdl,
            )
        else:
            ops.moe_combine_add_bf16(
                buf_y_sorted, buf_inv_order, buf_weights, buf_out, x, x, True, use_pdl,
            )
    return x


def encoder_forward(self, model, rows, state=None):
    """Level 4 ``UnifiedEncoder.forward``: the source-row norm
    (``[tokens, streams, source width]`` in FP32, the largest element-wise pass of the encoder)
    runs compiled; the blocks use the fast CUDA path when applicable."""

    if torch.is_grad_enabled() or not rows.is_cuda:
        return _EAGER_ENCODER(self, model, rows, state)
    geometry, name = self.sources[model], M._key(model)
    state = self.states[name] if state is None else state
    if tuple(rows.shape[1:]) != (geometry.streams, geometry.width):
        raise ValueError(
            f"{model} rows have shape {tuple(rows.shape)}; "
            f"expected [tokens, {geometry.streams}, {geometry.width}]")
    projected = M._compiled(_encoder_input)(rows, self.gains[name], self.maps[name])
    tokens, streams, width = projected.shape
    x = projected.reshape(tokens * streams, width)
    layout = M.Layout(
        tokens, streams, torch.arange(tokens, device=rows.device), self.config,
        chunk=self.attention_chunk)
    if _can_run_fast_blocks(self.blocks, x, layout):
        x = _run_fast_blocks(self.blocks, x, state, layout)
    else:
        for block in self.blocks:
            x, _ = block(x, state=state, layout=layout)
    return x.view(tokens, streams, width), x.new_zeros((), dtype=torch.float32)


def decoder_forward(self, start, *, state, memory, source_state, source_positions,
                    target_positions, limits, extra_blocks=None):
    if torch.is_grad_enabled() or not start.is_cuda:
        return _EAGER_DECODER(
            self, start, state=state, memory=memory, source_state=source_state,
            source_positions=source_positions, target_positions=target_positions,
            limits=limits, extra_blocks=extra_blocks)
    tokens, streams, width = start.shape
    # Detect expanded [T, S, d] view (stride(1) == 0) from UnifiedHead.start so we skip expand+clone copies!
    start_tok = start[:, 0, :] if (start.stride(1) == 0 and start.stride(2) == 1) else None
    layout = M.Layout(
        tokens, streams, target_positions.to(start.device), self.config,
        memory_tokens=memory.shape[0], memory_streams=memory.shape[1],
        memory_positions=source_positions, limits=limits, chunk=self.attention_chunk)
    all_blocks = list(self.blocks) + list(extra_blocks or ())
    if start_tok is not None and _can_run_fast_blocks(all_blocks, start_tok, layout, memory=memory):
        x = _run_fast_blocks(
            all_blocks, start_tok, state, layout, memory=memory, memory_state=source_state, start_tok=start_tok,
        )
    else:
        x = start.reshape(tokens * streams, width)
        if _can_run_fast_blocks(all_blocks, x, layout, memory=memory):
            x = _run_fast_blocks(all_blocks, x, state, layout, memory=memory, memory_state=source_state)
        else:
            inputs = dict(state=state, layout=layout, memory=memory, memory_state=source_state)
            for block in all_blocks:
                x, _ = block(x, **inputs)
    return x.view(tokens, streams, width), x.new_zeros((), dtype=torch.float32)


def _compiled(function):
    if function not in _COMPILED:
        _COMPILED[function] = torch.compile(function, dynamic=True, backend=M.COMPILE_BACKEND)
    return _COMPILED[function]


def head_forward(self, states):
    """``UnifiedHead.forward`` under torch.compile (no-grad CUDA): the FP32 norm is fused
    instead of materialized. Same explicit casts; the mean reduction order may differ
    (near-exact)."""

    if torch.is_grad_enabled() or not states.is_cuda:
        return _EAGER_HEAD(self, states)
    return _compiled(_EAGER_HEAD)(self, states)


def _reset_compiled():
    import torch._dynamo

    M._COMPILED.clear()
    _COMPILED.clear()
    torch._dynamo.reset()


# Fused glue (``PMT_FAST_FUSED_GLUE=1``, levels >= 4; off by default): fewer passes over the
# ``[rows, width]`` activations around the opaque kernels, same values (see each function).
# ``tune`` (``PMT_FAST_GLUE_TUNE=1``) also lets Inductor tune its own kernels' launch
# configurations (coordinate descent; reduction block sizes may change, so FP32 sums may round
# differently before the BF16 casts).

_GLUE = settings.current().fused_glue
_GLUE_TUNE = settings.current().glue_tune
_INDUCTOR_DEFAULTS: dict = {}


def _apply_tune(tune: bool) -> None:
    import torch._inductor.config as inductor

    settings = {"coordinate_descent_tuning": True}
    if not _INDUCTOR_DEFAULTS:
        _INDUCTOR_DEFAULTS.update({name: getattr(inductor, name) for name in settings})
    for name, value in settings.items():
        setattr(inductor, name, value if tune else _INDUCTOR_DEFAULTS[name])


def set_fused_glue(enabled: bool, tune: bool = False) -> None:
    """Turn the fused glue (and its Inductor tuning) on or off for this process; compiled
    regions retrace."""

    global _GLUE, _GLUE_TUNE
    if (bool(enabled), bool(tune)) == (_GLUE, _GLUE_TUNE):
        return
    _GLUE, _GLUE_TUNE = bool(enabled), bool(tune)
    _apply_tune(_GLUE_TUNE)
    _reset_compiled()


if _GLUE_TUNE:
    _apply_tune(True)


# Levels are cumulative: 1 native-window attention (bitwise), 2 + grouped experts without host
# sync, 3 + compiled output head (and, in the runtime, the compiled frozen K/V projection), 4 +
# whole blocks and the encoder input norm compiled around the fast kernels (custom ops), 5 +
# FlashAttention-2 varlen windows (exact key intervals, no mask) instead of the masked CUTLASS
# kernel, 6 + the tuned grouped-expert launch (``kernels``: column tiles fastest, unmasked
# weight loads, separate up/down tiles; bitwise identical to level 5). Opt-in on levels >= 5:
# ``PMT_FAST_TILED_ATTENTION=1`` (or ``set_tiled_attention``) swaps the FlashAttention-2
# windows for the tiled kernel (same keys; FP32-accumulation rounding
# differences only).
LEVELS = (0, 1, 2, 3, 4, 5, 6)
# The private ops levels >= 1 call, as Torch 2.7.0 declares them (unchanged in 2.11.0's
# native_functions.yaml).
_PINNED_SCHEMAS = {
    "_efficient_attention_forward": (
        "aten::_efficient_attention_forward(Tensor query, Tensor key, Tensor value, "
        "Tensor? bias, Tensor? cu_seqlens_q, Tensor? cu_seqlens_k, SymInt? max_seqlen_q, "
        "SymInt? max_seqlen_k, float dropout_p, int custom_mask_type, "
        "bool compute_log_sumexp=False, *, float? scale=None, Tensor? seqlen_k=None, "
        "int? window_size=None) -> (Tensor output, Tensor logsumexp, Tensor philox_seed, "
        "Tensor philox_offset, SymInt max_seqlen_batch_q, SymInt max_seqlen_batch_k)"),
    "_flash_attention_forward": (
        "aten::_flash_attention_forward(Tensor query, Tensor key, Tensor value, "
        "Tensor? cum_seq_q, Tensor? cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, "
        "bool is_causal, bool return_debug_mask, *, float? scale=None, "
        "SymInt? window_size_left=None, SymInt? window_size_right=None, Tensor? seqused_k=None, "
        "Tensor? alibi_slopes=None) -> (Tensor output, Tensor softmax_logsumexp, "
        "Tensor rng_state, Tensor unused, Tensor debug_attn_mask)"),
}


def _compatible(name: str) -> bool:
    """Whether Torch's current schema of ``name`` still accepts the pinned call: the pinned
    arguments and returns unchanged, any new arguments optional (Torch 2.14 appends
    ``block_table`` / ``num_splits`` to ``_flash_attention_forward``)."""

    # torch._C.parse_schema is private, but it is how Torch itself turns schema strings into
    # FunctionSchema objects, the type the live op exposes as ``_schema``.
    pinned = torch._C.parse_schema(_PINNED_SCHEMAS[name])
    current = getattr(torch.ops.aten, name).default._schema
    old, new = pinned.arguments, current.arguments
    same = [str(a.type) == str(b.type) and a.name == b.name for a, b in zip(old, new)]
    extra_optional = all(arg.has_default_value() for arg in new[len(old):])
    returns = [str(r.type) for r in pinned.returns] == [str(r.type) for r in current.returns]
    return len(new) >= len(old) and all(same) and extra_optional and returns


def install(enabled: int = 1) -> None:
    """Set the no-grad executor level for every translator forward in this process (0: eager)."""

    global _LEVEL, _HAS_CUDA_OPS
    target = int(enabled)
    if target not in LEVELS:
        raise ValueError(f"fast inference level must be one of {LEVELS}")
    if target == _LEVEL:
        return
    if target >= 6 and torch.cuda.is_available():
        from speculative_encoding.translator._cuda_ops import get_ops

        _HAS_CUDA_OPS = get_ops() is not None
    else:
        _HAS_CUDA_OPS = False
    if target and torch.cuda.is_available() and (
        torch.__version__.split("+")[0] != "2.7.0"
    ):
        # The paper ran Torch 2.7.0; another Torch works if the private attention ops it
        # calls still accept 2.7's calls (2.11 keeps the schemas; 2.14 adds optional ones).
        changed = [name for name in _PINNED_SCHEMAS if not _compatible(name)]
        if changed:
            raise RuntimeError(
                f"Torch {torch.__version__}: private attention op schemas differ from "
                f"Torch 2.7.0: {changed}")
    if target >= 2 and torch.cuda.is_available():
        # Initialize Triton's CUDA driver here: its lazy first-use init is not thread-safe
        # (token-parallel threads).
        import triton

        triton.runtime.driver.active.get_current_device()
    M.window_attention = window_attention if target >= 1 else _EAGER_ATTENTION
    M.WindowPlan.__init__ = _plan_init if target >= 1 else _EAGER_PLAN_INIT
    M.RoutedFeedForward.forward = moe_forward if target >= 2 else _EAGER_MOE
    M.UnifiedHead.forward = head_forward if target >= 3 else _EAGER_HEAD
    M.UnifiedBlock.forward = block_forward if target >= 4 else _EAGER_BLOCK
    M.UnifiedEncoder.forward = encoder_forward if target >= 4 else _EAGER_ENCODER
    M.UnifiedDecoder.forward = decoder_forward if target >= 6 else _EAGER_DECODER
    M.UnifiedHead.start = _fast_head_start if target >= 6 else _EAGER_HEAD_START
    M.rope_tables = _fast_rope_tables if target >= 6 else _EAGER_ROPE_TABLES
    _LEVEL = target
    _reset_compiled()
