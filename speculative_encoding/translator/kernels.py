"""Triton kernels for no-grad top-2 expert dispatch, based on Jeff Zheng's executors. The row-count arguments
(``N``, ``BLOCKS``) are runtime values, not ``tl.constexpr``: every document length would otherwise compile new
kernels.

All dispatch sizes stay on the device (grids are bounded by the row count), so no expert count reaches the host.
"""

import threading
import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_GELU_TABLES = {}


def gelu_table(device):
    """``F.gelu`` of every BF16 bit pattern: a lookup reproduces eager BF16 GELU exactly."""

    key = str(device)
    if key not in _GELU_TABLES:
        bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
        _GELU_TABLES[key] = F.gelu(bits.view(torch.bfloat16))
    return _GELU_TABLES[key]


# Dispatch metadata.
@triton.jit
def _histogram(Keys,Counts,N,BLOCKS,EXPERTS:tl.constexpr,BLOCK:tl.constexpr):
    block=tl.program_id(0);i=block*BLOCK+tl.arange(0,BLOCK)
    keys=tl.load(Keys+i,mask=i<N,other=0)
    expert=tl.arange(0,EXPERTS)
    hits=(keys[None,:]==expert[:,None])&(i[None,:]<N)
    counts=tl.sum(hits.to(tl.int32),1)
    tl.store(Counts+expert*BLOCKS+block,counts)


@triton.jit
def _prefix(Inclusive,Cu,Counts,TileEnds,BLOCKS,EXPERTS:tl.constexpr,BM:tl.constexpr):
    e=tl.arange(0,EXPERTS)
    count=tl.load(Inclusive+e*BLOCKS+BLOCKS-1)
    ends=tl.cumsum(count,0)
    tiles=tl.cumsum((count+BM-1)//BM,0)
    tl.store(Cu+e+1,ends);tl.store(Cu,0)
    tl.store(Counts+e,count);tl.store(TileEnds+e,tiles)


@triton.jit
def _scatter(Keys,Inclusive,Cu,Order,N,BLOCKS,EXPERTS:tl.constexpr,BLOCK:tl.constexpr):
    block=tl.program_id(0);i=block*BLOCK+tl.arange(0,BLOCK)
    keys=tl.load(Keys+i,mask=i<N,other=0)
    e=tl.arange(0,EXPERTS)
    hits=(keys[None,:]==e[:,None])&(i[None,:]<N)
    rank=tl.cumsum(hits.to(tl.int32),1)-1
    previous=tl.load(Inclusive+e*BLOCKS+block-1,mask=block>0,other=0)
    start=tl.load(Cu+e)+previous
    destination=start[:,None]+rank
    tl.store(Order+destination,i[None,:],mask=hits)


def dispatch_metadata(keys, experts, bm):
    """Stable expert grouping of the flat route ids (same order as ``argsort(stable=True)``), counts, starts and
    per-expert tile ends, without a host sync."""

    block = 256
    blocks = triton.cdiv(keys.numel(), block)
    by_block = torch.empty(experts, blocks, device=keys.device, dtype=torch.int32)
    _histogram[(blocks,)](keys, by_block, keys.numel(), blocks, experts, block, num_warps=4)
    inclusive = by_block.cumsum(1, dtype=torch.int32)
    cu = torch.empty(experts + 1, device=keys.device, dtype=torch.int32)
    counts = torch.empty(experts, device=keys.device, dtype=torch.int32)
    tile_ends = torch.empty_like(counts)
    _prefix[(1,)](inclusive, cu, counts, tile_ends, blocks, experts, bm, num_warps=4)
    order = torch.empty(keys.numel(), device=keys.device, dtype=torch.int64)
    _scatter[(blocks,)](keys, inclusive, cu, order, keys.numel(), blocks, experts, block, num_warps=4)
    return counts, cu[:-1], order, tile_ends


# Grouped experts and combine.
@triton.jit
def _gelu(x):
    return (0.5 * x) * (1.0 + libdevice.erf(x * 0.7071067811865476))


@triton.jit
def _grouped(A, W, Order, Starts, Counts, TileEnds, Out, GeluTable,
             ar: tl.constexpr, ak: tl.constexpr,
             we: tl.constexpr, wk: tl.constexpr, wn: tl.constexpr,
             INNER: tl.constexpr, OUTER: tl.constexpr, EXPERTS: tl.constexpr,
             TOP: tl.constexpr, UP: tl.constexpr, GELU_MODE: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWIZZLE: tl.constexpr = False, EVEN: tl.constexpr = False):
    if SWIZZLE:  # 1-D grid, column tiles fastest: the CTAs of one row tile run together and share its A rows in L2
        tile, coltile = tl.program_id(0) // ((OUTER + BN - 1) // BN), tl.program_id(0) % ((OUTER + BN - 1) // BN)
    else:
        tile, coltile = tl.program_id(0), tl.program_id(1)
    ends = tl.load(TileEnds + tl.arange(0, triton.next_power_of_2(EXPERTS)),
                   mask=tl.arange(0, triton.next_power_of_2(EXPERTS)) < EXPERTS, other=2147483647)
    expert = tl.sum((tile >= ends).to(tl.int32))
    if expert < EXPERTS:
        tile_start = tl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
        begin = tl.load(Starts + expert)
        count = tl.load(Counts + expert)
        local = (tile - tile_start) * BM + tl.arange(0, BM)
        position = begin.to(tl.int64) + local
        order = tl.load(Order + position, mask=local < count, other=0)
        row = order // TOP if UP else position
        cols = coltile * BN + tl.arange(0, BN)
        ks = tl.arange(0, BK)
        accum = tl.zeros((BM, BN), tl.float32)
        for block in range(tl.cdiv(INNER, BK)):
            inner = block * BK + ks
            if EVEN:  # INNER % BK == 0 and OUTER % BN == 0: only the row mask (same values, unmasked weight loads)
                a = tl.load(A + row[:, None] * ar + inner[None, :] * ak, mask=local[:, None] < count, other=0)
                w = tl.load(W + expert * we + inner[:, None] * wk + cols[None, :] * wn)
            else:
                a = tl.load(A + row[:, None] * ar + inner[None, :] * ak,
                            mask=(local[:, None] < count) & (inner[None, :] < INNER), other=0)
                w = tl.load(W + expert * we + inner[:, None] * wk + cols[None, :] * wn,
                            mask=(inner[:, None] < INNER) & (cols[None, :] < OUTER), other=0)
            accum = tl.dot(a, w, accum)
        destination = position if UP else order
        if GELU_MODE == 2:
            bits=accum.to(tl.bfloat16).to(tl.int16,bitcast=True).to(tl.int32)&65535
            accum=tl.load(GeluTable+bits)
        elif GELU_MODE == 1:
            accum = _gelu(accum.to(tl.bfloat16).to(tl.float32))
        tl.store(Out + destination[:, None] * OUTER + cols[None, :], accum,
                 mask=(local[:, None] < count) & (cols[None, :] < OUTER))


@triton.jit
def _combine(Output, Weights, Chosen, Update, Result, N, WIDTH:tl.constexpr, BLOCK:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    row,col=i//WIDTH,i%WIDTH
    first=tl.load(Output+row*2*WIDTH+col,mask=i<N,other=0).to(tl.float32)
    second=tl.load(Output+(row*2+1)*WIDTH+col,mask=i<N,other=0).to(tl.float32)
    w0=tl.load(Weights+row*2,mask=i<N,other=0)
    w1=tl.load(Weights+row*2+1,mask=i<N,other=0)
    a=(first*w0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    b=(second*w1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    a=tl.where(w0>0,a,0.0);b=tl.where(w1>0,b,0.0)
    e0=tl.load(Chosen+row*2,mask=i<N,other=0)
    e1=tl.load(Chosen+row*2+1,mask=i<N,other=0)
    # The reference accumulates in expert-index order, starting from BF16 zero.
    low=tl.where(e0<e1,a,b);high=tl.where(e0<e1,b,a)
    low=(0.0+low).to(tl.bfloat16).to(tl.float32)
    routed=(low+high).to(tl.bfloat16).to(tl.float32)
    dense=tl.load(Update+i,mask=i<N,other=0).to(tl.float32)
    tl.store(Result+i,dense+routed,mask=i<N)


# BM, BN, BK, warps, stages. The original default was (128, 128, 64, 8, 3); BN 256 is 12% faster on H200 for an 8k-token
# document (14.1 -> 12.5 ms per call) and bitwise identical (same BK).
TILES = (128, 256, 64, 8, 3)


@triton.jit
def _scatter_with_inv(Keys, Inclusive, Cu, Order, InvOrder, N, BLOCKS, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    i = block * BLOCK + tl.arange(0, BLOCK)
    keys = tl.load(Keys + i, mask=i < N, other=0)
    e = tl.arange(0, EXPERTS)
    hits = (keys[None, :] == e[:, None]) & (i[None, :] < N)
    rank = tl.cumsum(hits.to(tl.int32), 1) - 1
    previous = tl.load(Inclusive + e * BLOCKS + block - 1, mask=block > 0, other=0)
    start = tl.load(Cu + e) + previous
    destination = start[:, None] + rank
    tl.store(Order + destination, i[None, :].to(tl.int32), mask=hits)
    inv_dest = tl.sum(tl.where(hits, destination, 0), axis=0)
    tl.store(InvOrder + i, inv_dest, mask=i < N)


@triton.jit
def _prefix_offs(Inclusive, Cu, BLOCKS, EXPERTS: tl.constexpr):
    e = tl.arange(0, EXPERTS)
    count = tl.load(Inclusive + e * BLOCKS + BLOCKS - 1)
    ends = tl.cumsum(count, 0)
    tl.store(Cu + e + 1, ends)
    tl.store(Cu, 0)


def dispatch_metadata_inv(keys, experts):
    """Device-only expert grouping returning ``(offs, order, inv_order)`` in int32."""

    n = keys.numel()
    if experts == 8 and keys.is_cuda and keys.dtype == torch.int32:
        from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

        ops = get_ops()
        if ops is not None:
            offs = torch.empty(8, device=keys.device, dtype=torch.int32)
            order = torch.empty(n, device=keys.device, dtype=torch.int32)
            inv_order = torch.empty(n, device=keys.device, dtype=torch.int32)
            ops.moe_dispatch_e8_cuda(keys.contiguous(), offs, order, inv_order, pdl_enabled(keys.device))
            return offs, order, inv_order

    block = 256
    blocks = triton.cdiv(n, block)
    by_block = torch.empty(experts, blocks, device=keys.device, dtype=torch.int32)
    _histogram[(blocks,)](keys, by_block, n, blocks, experts, block, num_warps=4)
    inclusive = by_block.cumsum(1, dtype=torch.int32)
    cu = torch.empty(experts + 1, device=keys.device, dtype=torch.int32)
    _prefix_offs[(1,)](inclusive, cu, blocks, experts, num_warps=4)
    order = torch.empty(n, device=keys.device, dtype=torch.int32)
    inv_order = torch.empty(n, device=keys.device, dtype=torch.int32)
    _scatter_with_inv[(blocks,)](keys, inclusive, cu, order, inv_order, n, blocks, experts, block, num_warps=4)
    return cu[1:], order, inv_order


_HOST_OFFS_TL = threading.local()


def _host_offs(experts: int) -> torch.Tensor:
    cache = getattr(_HOST_OFFS_TL, "bufs", None)
    if cache is None:
        cache = {}
        _HOST_OFFS_TL.bufs = cache
    buf = cache.get(experts)
    if buf is None:
        buf = torch.empty(experts, dtype=torch.int32, pin_memory=True)
        cache[experts] = buf
    return buf


def _use_per_expert_cublaslt(device: torch.device, rows: int) -> bool:
    if torch.cuda.is_current_stream_capturing():
        return False
    # torch._grouped_mm only has a fast path on sm90/sm100/sm103; on consumer GPUs (sm80/86/89/120)
    # always prefer cublasLt per-expert FFN over _grouped_mm's slow host-syncing fallback.
    major, minor = torch.cuda.get_device_capability(device)
    has_fast_grouped_mm = hasattr(torch, "_grouped_mm") and (major == 9 or (major == 10 and minor <= 3))
    return rows >= 32768 or not has_fast_grouped_mm


def top2_experts_with_dense(z, up, down, up_t, down_t, chosen, weights, dense_up_w, dense_dn_w, residual=None):
    """Fused dense FFN + top-2 MoE (+ optional residual add) with zero-overhead async overlap."""

    with torch.cuda.device(z.device):
        from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

        ops = get_ops()
        experts, width, ffn = up.shape
        rows = z.shape[0]
        use_pdl = pdl_enabled(z.device)
        z_c = z.contiguous()
        flat = chosen.reshape(-1).contiguous()
        offs, order, inv_order = dispatch_metadata_inv(flat, experts)
        use_per_expert = ops is not None and _use_per_expert_cublaslt(z.device, rows)
        host_offs = ev = None
        if use_per_expert:
            host_offs = _host_offs(experts)
            host_offs.copy_(offs, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()

        z_sorted = torch.empty((flat.numel(), width), device=z.device, dtype=z.dtype)
        ops.moe_gather_bf16(z_c, order, z_sorted, 2, use_pdl)

        dense_h = ops.cublaslt_gemm_gelu(z_c, dense_up_w)
        if residual is not None:
            dense = torch.addmm(residual.contiguous(), dense_h, dense_dn_w.t())
        else:
            dense = F.linear(dense_h, dense_dn_w)
        del dense_h

        if use_per_expert:
            ev.synchronize()
            y_sorted = torch.empty((flat.numel(), width), device=z.device, dtype=z.dtype)
            ops.moe_cublaslt_ffn_bf16(z_sorted, up_t, down_t, y_sorted, host_offs.tolist(), 2)
        else:
            h = torch._grouped_mm(z_sorted, up, offs=offs)
            ops.inplace_gelu_bf16(h, use_pdl)
            y_sorted = torch._grouped_mm(h, down, offs=offs)
            del h

        result = torch.empty_like(dense)
        ops.moe_combine_add_bf16(
            y_sorted, inv_order, weights.to(torch.float32).contiguous(),
            dense.contiguous(), dense.contiguous(), result, False, use_pdl,
        )
        return result


def top2_experts(z, up, down, chosen, weights, dense, tuned=False, residual=None):
    """``[residual + ] dense + sum_k w_k * gelu(z @ up[e_k]) @ down[e_k]`` for top-2 routes, in BF16.

    ``z`` ``[rows, width]`` BF16; ``up`` ``[experts, width, ffn]`` and ``down`` ``[experts, ffn, width]`` BF16;
    ``chosen`` ``[rows, 2]``; ``weights`` ``[rows, 2]`` FP32; ``dense`` ``[rows, width]`` BF16."""

    with torch.cuda.device(z.device):
        return _top2_experts(z, up, down, chosen, weights, dense, tuned, residual=residual)


# Level 6 (``tuned=True``): the same kernel with the column tiles fastest in a 1-D grid (A-row reuse in L2), unmasked
# weight loads, and separate tiles for the up (K 512, N 2048) and down (K 2048, N 512) projections. Per-element
# accumulation order is unchanged (sequential K blocks into one FP32 accumulator), so outputs are bitwise identical.
# H200, 8,192-token document: 12.4 -> 11.3 ms per call
# (up + GELU 7.6 -> 6.7 ms, down 4.0 -> 3.3-3.5 ms). torch._grouped_mm (Torch 2.9.1) was bitwise too but
# slower: 13.4 ms vs 11.7 (shipped) / 10.8 ms (tuned) on that build.
TUNED_UP = (128, 128, 64, 4, 3)
TUNED_DOWN = (128, 256, 32, 8, 5)
# GELU mode 1 (erf in FP32 in the kernel) is 0.6 ms faster per call but differs from eager F.gelu on 11
# of the 65,536 BF16 inputs; an erf + bitset-fix variant was exact but 4x slower (dropped).
TUNED_SWIZZLE, TUNED_EVEN, TUNED_GELU = True, True, 2


def _top2_experts(z, up, down, chosen, weights, dense, tuned=False, residual=None):
    experts, width, ffn = up.shape
    if (
        tuned
        and hasattr(torch, "_grouped_mm")
        and z.dtype == torch.bfloat16
        and width % 8 == 0
        and ffn % 8 == 0
    ):
        from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

        ops = get_ops()
        if ops is not None:
            use_pdl = pdl_enabled(z.device)
            z_c = z.contiguous()
            flat = chosen.reshape(-1).contiguous()
            offs, order, inv_order = dispatch_metadata_inv(flat, experts)
            z_sorted = torch.empty((flat.numel(), width), device=z.device, dtype=z.dtype)
            ops.moe_gather_bf16(z_c, order, z_sorted, 2, use_pdl)
            h = torch._grouped_mm(z_sorted, up, offs=offs)
            ops.inplace_gelu_bf16(h, use_pdl)
            y_sorted = torch._grouped_mm(h, down, offs=offs)
            result = torch.empty_like(dense)
            has_res = residual is not None
            res_t = residual.contiguous() if has_res else dense
            ops.moe_combine_add_bf16(
                y_sorted, inv_order, weights.to(torch.float32).contiguous(),
                dense.contiguous(), res_t, result, has_res, use_pdl,
            )
            return result

    up_tiles, down_tiles = (TUNED_UP, TUNED_DOWN) if tuned else (TILES, TILES)
    flat = chosen.reshape(-1).contiguous()
    counts, starts, order, tile_ends = dispatch_metadata(flat, experts, up_tiles[0])
    table = gelu_table(z.device)
    hidden = torch.empty(flat.numel(), ffn, device=z.device, dtype=z.dtype)
    _grouped_launch(z, up, order, starts, counts, tile_ends, hidden, table, width, ffn, experts, True, TUNED_GELU if tuned else 2, up_tiles, tuned,
                    enable_fp_fusion=False)
    if down_tiles[0] != up_tiles[0]:
        tile_ends = ((counts + down_tiles[0] - 1) // down_tiles[0]).cumsum(0, dtype=torch.int32)
    output = torch.empty(flat.numel(), width, device=z.device, dtype=z.dtype)
    _grouped_launch(hidden, down, order, starts, counts, tile_ends, output, table, ffn, width, experts, False, 0, down_tiles, tuned)
    result = torch.empty_like(dense)
    _combine[(triton.cdiv(dense.numel(), 256),)](output, weights.contiguous(), chosen.contiguous(), dense, result, dense.numel(), width, 256,
                                                 enable_fp_fusion=False)
    return result if residual is None else residual + result


def _grouped_launch(a, w, order, starts, counts, tile_ends, out, table, inner, outer, experts, up, gelu_mode, tiles, tuned, **options):
    bm, bn, bk, warps, stages = tiles
    max_tiles = triton.cdiv(order.numel(), bm) + experts
    swizzle = tuned and TUNED_SWIZZLE
    extra = dict(SWIZZLE=swizzle, EVEN=TUNED_EVEN and inner % bk == 0 and outer % bn == 0) if tuned else {}
    grid = (max_tiles * triton.cdiv(outer, bn),) if swizzle else (max_tiles, triton.cdiv(outer, bn))
    _grouped[grid](a, w, order, starts, counts, tile_ends, out, table, *a.stride(), *w.stride(), inner, outer, experts, 2, up, gelu_mode,
                   bm, bn, bk, num_warps=warps, num_stages=stages, **extra, **options)


@triton.jit
def _depth_readout_rms_kernel(
    States, Readout, Out,
    T, L,
    s_t, s_s, o_l, o_t,
    eps,
    HAS_READOUT: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    l = tl.program_id(0)
    t = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    if HAS_READOUT:
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for s in tl.static_range(S):
            w = tl.load(Readout + l * S + s).to(tl.float32)
            x = tl.load(States + t.to(tl.int64) * s_t + s * s_s + d, mask=mask, other=0.0).to(tl.float32)
            acc += w * x
        val = acc.to(States.dtype.element_ty).to(tl.float32)
    else:
        val = tl.load(States + t.to(tl.int64) * s_t + l * s_s + d, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(val * val, axis=0) / D
    scale = tl.rsqrt(ms + eps)
    tl.store(Out + l.to(tl.int64) * o_l + t.to(tl.int64) * o_t + d, (val * scale).to(Out.dtype.element_ty), mask=mask)


def depth_readout_unit_rms(states: torch.Tensor, readout: torch.Tensor | None, layers: int, eps: float, out: torch.Tensor | None = None) -> torch.Tensor:
    T, S, D = states.shape
    if out is None:
        out = torch.empty((layers, T, D), device=states.device, dtype=states.dtype)
    if T == 0:
        return out
    if readout is not None and D == 768 and S <= 16 and states.dtype == torch.bfloat16:
        from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

        ops = get_ops()
        if ops is not None:
            ops.depth_readout_unit_rms_bf16(
                states.contiguous(), readout.contiguous(), out, float(eps), True, pdl_enabled(states.device)
            )
            return out
    block_d = triton.next_power_of_2(D)
    has_readout = readout is not None
    ro = readout.contiguous() if has_readout else states
    with torch.cuda.device(states.device):
        _depth_readout_rms_kernel[(layers, T)](
            states, ro, out, T, layers,
            states.stride(0), states.stride(1), out.stride(0), out.stride(1),
            float(eps),
            HAS_READOUT=has_readout, S=S, D=D, BLOCK_D=block_d,
            num_warps=4,
        )
    return out


@triton.jit
def _kv_epilogue_rope_store_kernel(
    Proj, Cos, Sin, KNorm, BiasR, BiasK, BiasV, PerpSq, Out,
    L, T, H_off,
    p_l, p_t, o_l, o_kv, o_t, o_h,
    eps_h, eps_k, inv_D,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    R_DIM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_KNORM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    l = tl.program_id(0)
    t = tl.program_id(1)
    kv_dim = KV_HEADS * HEAD_DIM
    p_base = Proj + l.to(tl.int64) * p_l + t.to(tl.int64) * p_t

    r_idx = tl.arange(0, BLOCK_R)
    r_mask = r_idx < R_DIM
    r_val = tl.load(p_base + 2 * kv_dim + r_idx, mask=r_mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        r_val = r_val + tl.load(BiasR + l * R_DIM + r_idx, mask=r_mask, other=0.0).to(tl.float32)
        perp = tl.load(PerpSq + l).to(tl.float32)
    else:
        perp = 0.0
    inv_rms_h = tl.rsqrt((tl.sum(r_val * r_val, axis=0) + perp) * inv_D + eps_h)

    j0 = tl.arange(0, BLOCK_HALF)
    j_mask = j0 < HALF_DIM
    j1 = j0 + HALF_DIM
    c0 = tl.load(Cos + t.to(tl.int64) * HEAD_DIM + j0, mask=j_mask, other=0.0).to(tl.float32)
    c1 = tl.load(Cos + t.to(tl.int64) * HEAD_DIM + j1, mask=j_mask, other=0.0).to(tl.float32)
    s0 = tl.load(Sin + t.to(tl.int64) * HEAD_DIM + j0, mask=j_mask, other=0.0).to(tl.float32)
    s1 = tl.load(Sin + t.to(tl.int64) * HEAD_DIM + j1, mask=j_mask, other=0.0).to(tl.float32)
    if HAS_KNORM:
        kn0 = tl.load(KNorm + l * HEAD_DIM + j0, mask=j_mask, other=0.0).to(tl.float32)
        kn1 = tl.load(KNorm + l * HEAD_DIM + j1, mask=j_mask, other=0.0).to(tl.float32)

    out_t_base = Out + l.to(tl.int64) * o_l + (H_off + t).to(tl.int64) * o_t
    for h in tl.static_range(KV_HEADS):
        h_off = h * HEAD_DIM
        k0 = tl.load(p_base + h_off + j0, mask=j_mask, other=0.0).to(tl.float32)
        k1 = tl.load(p_base + h_off + j1, mask=j_mask, other=0.0).to(tl.float32)
        v0 = tl.load(p_base + kv_dim + h_off + j0, mask=j_mask, other=0.0).to(tl.float32)
        v1 = tl.load(p_base + kv_dim + h_off + j1, mask=j_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            k0 = k0 + tl.load(BiasK + l * kv_dim + h_off + j0, mask=j_mask, other=0.0).to(tl.float32)
            k1 = k1 + tl.load(BiasK + l * kv_dim + h_off + j1, mask=j_mask, other=0.0).to(tl.float32)
            v0 = v0 + tl.load(BiasV + l * kv_dim + h_off + j0, mask=j_mask, other=0.0).to(tl.float32)
            v1 = v1 + tl.load(BiasV + l * kv_dim + h_off + j1, mask=j_mask, other=0.0).to(tl.float32)
        k0 = (k0 * inv_rms_h).to(Out.dtype.element_ty).to(tl.float32)
        k1 = (k1 * inv_rms_h).to(Out.dtype.element_ty).to(tl.float32)
        v0 = v0 * inv_rms_h
        v1 = v1 * inv_rms_h
        if HAS_KNORM:
            kms = (tl.sum(tl.where(j_mask, k0 * k0, 0.0), axis=0) + tl.sum(tl.where(j_mask, k1 * k1, 0.0), axis=0)) / HEAD_DIM
            kscale = tl.rsqrt(kms + eps_k)
            k0 = (k0 * kscale).to(Out.dtype.element_ty).to(tl.float32) * kn0
            k1 = (k1 * kscale).to(Out.dtype.element_ty).to(tl.float32) * kn1
        rk0 = k0 * c0 - k1 * s0
        rk1 = k1 * c1 + k0 * s1
        o_k = out_t_base + h * o_h
        o_v = out_t_base + o_kv + h * o_h
        tl.store(o_k + j0, rk0.to(Out.dtype.element_ty), mask=j_mask)
        tl.store(o_k + j1, rk1.to(Out.dtype.element_ty), mask=j_mask)
        tl.store(o_v + j0, v0.to(Out.dtype.element_ty), mask=j_mask)
        tl.store(o_v + j1, v1.to(Out.dtype.element_ty), mask=j_mask)


def kv_epilogue_rope_store(
    proj: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
    h_off: int,
    kv_heads: int,
    head_dim: int,
    r_dim: int,
    target_width: int,
    eps_h: float,
    k_norm: torch.Tensor | None = None,
    eps_k: float = 1e-6,
    bias_r: torch.Tensor | None = None,
    bias_k: torch.Tensor | None = None,
    bias_v: torch.Tensor | None = None,
    perp_sq: torch.Tensor | None = None,
) -> None:
    L, T, _ = proj.shape
    if T == 0:
        return
    has_knorm = k_norm is not None
    has_bias = bias_r is not None
    if head_dim == 128 and r_dim % 8 == 0 and proj.dtype == torch.bfloat16 and out.dtype == torch.bfloat16:
        from speculative_encoding.translator._cuda_ops import get_ops, pdl_enabled

        ops = get_ops()
        if ops is not None:
            dummy = proj
            ops.kv_epilogue_rope_store_bf16(
                proj, cos.contiguous(), sin.contiguous(),
                k_norm.to(torch.bfloat16).contiguous() if has_knorm else dummy,
                bias_r.contiguous() if has_bias else dummy,
                bias_k.contiguous() if has_bias else dummy,
                bias_v.contiguous() if has_bias else dummy,
                perp_sq.contiguous() if has_bias else dummy,
                out,
                int(h_off), int(kv_heads), int(head_dim), int(r_dim), int(target_width),
                float(eps_h), float(eps_k) if eps_k is not None else 1e-6,
                has_knorm, has_bias, pdl_enabled(proj.device),
            )
            return
    dummy = proj
    with torch.cuda.device(proj.device):
        _kv_epilogue_rope_store_kernel[(L, T)](
            proj, cos.contiguous(), sin.contiguous(),
            k_norm.contiguous() if has_knorm else dummy,
            bias_r.contiguous() if has_bias else dummy,
            bias_k.contiguous() if has_bias else dummy,
            bias_v.contiguous() if has_bias else dummy,
            perp_sq.contiguous() if has_bias else dummy,
            out,
            L, T, int(h_off),
            proj.stride(0), proj.stride(1),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            float(eps_h), float(eps_k) if eps_k is not None else 1e-6, 1.0 / float(target_width),
            KV_HEADS=int(kv_heads),
            HEAD_DIM=int(head_dim),
            HALF_DIM=int(head_dim // 2),
            BLOCK_HALF=triton.next_power_of_2(int(head_dim // 2)),
            R_DIM=int(r_dim),
            BLOCK_R=triton.next_power_of_2(int(r_dim)),
            HAS_KNORM=has_knorm,
            HAS_BIAS=has_bias,
            num_warps=4,
        )
