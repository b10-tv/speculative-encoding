"""JIT-compiled CUDA C++ kernels for speculative-encoding (sm80+ portable, optional sm90+ PDL)."""

from __future__ import annotations

import os
import threading

import torch

_LOCK = threading.Lock()
_MOD = None
_FAILED = False

_CPP_SRC = r"""
#include <torch/extension.h>

void nvfp4_quantize_bf16(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double inv_global_scale,
    bool use_pdl);
void nvfp4_gemm_bf16(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor c_in,
    torch::Tensor out,
    double alpha,
    double beta,
    bool gelu);
void nvfp4_gemm_fp4out_gelu(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor d_q,
    torch::Tensor d_s,
    torch::Tensor d_scale,
    double alpha,
    bool gelu);
void nvfp4_moe_dispatch_e8(
    torch::Tensor chosen,
    torch::Tensor offs_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl);
void nvfp4_moe_ffn_fp4out_bf16(
    torch::Tensor z_q,
    torch::Tensor z_s,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    torch::Tensor d_scale,
    std::vector<int64_t> ends,
    int64_t nstreams);
void nvfp4_residual_rmsnorm_shift_router_quant_d768(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z_q,
    torch::Tensor out_z_s,
    torch::Tensor out_z_s_linear,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool has_add,
    bool use_pdl);
void nvfp4_moe_gather_packed_device_d768(
    torch::Tensor z_q,
    torch::Tensor z_s_linear,
    torch::Tensor order,
    torch::Tensor offs,
    torch::Tensor q_out,
    torch::Tensor s_out,
    int64_t top_k,
    bool use_pdl);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cmath>
#include <mutex>
#include <unordered_map>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define SPECENC_PDL_WAIT() cudaGridDependencySynchronize()
#define SPECENC_PDL_TRIGGER() cudaTriggerProgrammaticLaunchCompletion()
#else
#define SPECENC_PDL_WAIT() ((void)0)
#define SPECENC_PDL_TRIGGER() ((void)0)
#endif

template <typename Kernel, typename... Args>
static inline void launch_maybe_pdl(
    Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, bool use_pdl, Args... args) {
#if CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaFuncAttributes attr_fn{};
        if (cudaFuncGetAttributes(&attr_fn, (const void*)kernel) == cudaSuccess && attr_fn.binaryVersion >= 90) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = block;
            cfg.dynamicSmemBytes = 0;
            cfg.stream = stream;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            TORCH_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...) == cudaSuccess, "cudaLaunchKernelEx failed");
            return;
        }
    }
#endif
    kernel<<<grid, block, 0, stream>>>(args...);
}

__device__ __forceinline__ float fast_gelu(float x) {
    float u = x * (0.7978845608f + 0.035677408136f * x * x);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(u));
#else
    float t = tanhf(u);
#endif
    return 0.5f * x * (1.0f + t);
}

// Fast templated uint4 kernel for head_dim == 96 (48 pairs = 12 uint4 per head, 4 threads/head).
// Generic fallback for head_dim != 96 (e.g. 64, 128).
// Zero-division SMEM-cos kernel for cross-attn K (kind == 2, head_dim == 96):
// 1 CTA per source token tok: loads cos/sin[tok, 0..47] once into SMEM, 64 head-workers process Sk * H heads.
// Fast shared-memory depth readout + unit RMSNorm for D == 768, S <= 16:
// 1 CTA per token t, loads states[t, 0..S-1, 0..767] once into SMEM, 8 warps compute all L layers!
// Vectorized 16-byte uint4 KV epilogue + K-norm + half-split RoPE + direct [L, 2, H+T, kv_heads, 128] store.
// 128 threads (4 warps) per CTA, 1 warp per token t: zero __syncthreads() across the entire kernel!
struct AlgoKey {
    int device;
    int epilogue;
    int64_t N, K, M_bucket;
    bool operator==(const AlgoKey& o) const {
        return device == o.device && epilogue == o.epilogue && N == o.N && K == o.K && M_bucket == o.M_bucket;
    }
};

struct AlgoHash {
    size_t operator()(const AlgoKey& k) const {
        size_t h = (size_t)k.device * 31u + (size_t)k.epilogue;
        h = h * 1315423911u ^ (size_t)k.N;
        h = h * 1315423911u ^ (size_t)k.K;
        h = h * 1315423911u ^ (size_t)k.M_bucket;
        return h;
    }
};

struct AuxStreams {
    cudaStream_t streams[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_done[4] = {nullptr, nullptr, nullptr, nullptr};
    void* ws[4] = {nullptr, nullptr, nullptr, nullptr};
    void* hq_buf = nullptr;
    size_t hq_bytes = 0;
    void* hs_buf = nullptr;
    size_t hs_bytes = 0;
    void* disp_buf = nullptr;
    size_t disp_bytes = 0;
    void* hb_buf = nullptr;
    size_t hb_bytes = 0;
};
static std::mutex g_lt_mu;
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_lt_algos;
static std::unordered_map<int, cublasLtMatmulDesc_t> g_lt_desc_gelu;
static std::unordered_map<int, cublasLtMatmulDesc_t> g_lt_desc_none;
static thread_local std::unordered_map<int, AuxStreams> tl_lt_aux;
static constexpr size_t g_lt_ws_bytes = 32 * 1024 * 1024;

static AuxStreams& get_tl_aux(int dev) {
    auto it = tl_lt_aux.find(dev);
    if (it != tl_lt_aux.end()) return it->second;
    AuxStreams a{};
    TORCH_CHECK(cudaEventCreateWithFlags(&a.ev_start, cudaEventDisableTiming) == cudaSuccess, "cudaEventCreateWithFlags failed");
    for (int i = 0; i < 4; ++i) {
        if (i > 0) {
            TORCH_CHECK(cudaStreamCreateWithFlags(&a.streams[i], cudaStreamNonBlocking) == cudaSuccess, "cudaStreamCreateWithFlags failed");
        }
        TORCH_CHECK(cudaEventCreateWithFlags(&a.ev_done[i], cudaEventDisableTiming) == cudaSuccess, "cudaEventCreateWithFlags failed");
        TORCH_CHECK(cudaMalloc(&a.ws[i], g_lt_ws_bytes) == cudaSuccess, "cudaMalloc workspace failed");
    }
    auto res = tl_lt_aux.emplace(dev, a);
    return res.first->second;
}

static inline int64_t bucket_m(int64_t m) {
    if (m <= 256) return 256;
    int64_t p = 256;
    while ((p << 1) <= m && p < (1LL << 20)) p <<= 1;
    int64_t step = p >> 2;
    return ((m + step - 1) / step) * step;
}

// General vectorized uint4 RMSNorm for any width divisible by 8 (e.g. target embed_norm width=4096/5120/3840).
// 1 CTA (256 threads = 8 warps) per row.
// Fuses start.expand(T, Sq, 768) + x init + Block 0 norm_self(x) + self_shift[s]:
// 1 warp per token t (8 warps/CTA -> 8 tokens/CTA), normalizes start_tok[t] ONCE and writes all Sq streams!
// 1 warp (32 threads) per row of width 768 (96 uint4s = 3 uint4s/thread).
// 8 warps = 256 threads per CTA -> 8 rows per CTA.
// Fuses MoE combine (dense_plus_x + w0*y0 + w1*y1) with NEXT block's norm_self(x_new) + next_self_shift!
// Single-kernel top-2 router for E == 8 experts: softmax(logits + shift_logits), top2(logits + shift_logits + bias), renormalize.
// 5-in-1 fused FFN pre-pass for width=768, experts=8:
// x += add; content = RMSNorm(x) * norm_w; z = content + shift;
// logits = content @ router_w^T + shift_logits; chosen, weights = top2_softmax(logits, sel_bias).
// Loads router_w [8, 768] (12 KB) once into SMEM per CTA of 32 rows (8 warps x 4 rows/warp).
#if CUDART_VERSION >= 12080

__device__ __forceinline__ uint8_t cvt_f32x2_to_fp4x2(float a, float b) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000)
    unsigned short out;
    asm("{ .reg .b8 tmp;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n"
        "  mov.b16 %0, {tmp, 0}; }\n"
        : "=h"(out) : "f"(a), "f"(b));
    return (uint8_t)out;
#else
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
#endif
}

__device__ __forceinline__ int64_t nvfp4_sf_offset(int64_t r, int64_t c, int64_t n_col_blocks) {
    int64_t rb = r >> 7;
    int64_t cb = c >> 2;
    int64_t r_in = r & 127;
    int64_t c_in = c & 3;
    return ((rb * n_col_blocks + cb) << 9) + ((r_in & 31) << 4) + ((r_in >> 5) << 2) + c_in;
}

// Helper: warp-cooperatively quantize 16-element blocks held across pairs of lanes (lane0=elem0..7, lane1=elem8..15)
// where each thread holds 4 float2s (8 consecutive elements for one 8-element half of a 16-element block).
// Even lanes (lane & 1 == 0) own elems 0..7; odd lanes (lane & 1 == 1) own elems 8..15.
// For d=768: 32 lanes * 8 = 256 elems per pass, 3 passes (k_off = 0, 256, 512) -> 48 blocks (c = 0..47, n_col_blocks = 12).
__device__ __forceinline__ void warp_store_sf3_u32(
    uint8_t* s_out, int64_t row, int32_t lane, uint8_t sf0, uint8_t sf1, uint8_t sf2) {
    uint32_t b0_0 = (uint32_t)sf0;
    uint32_t b0_1 = __shfl_down_sync(0xffffffff, b0_0, 2);
    uint32_t b0_2 = __shfl_down_sync(0xffffffff, b0_0, 4);
    uint32_t b0_3 = __shfl_down_sync(0xffffffff, b0_0, 6);
    uint32_t b1_0 = (uint32_t)sf1;
    uint32_t b1_1 = __shfl_down_sync(0xffffffff, b1_0, 2);
    uint32_t b1_2 = __shfl_down_sync(0xffffffff, b1_0, 4);
    uint32_t b1_3 = __shfl_down_sync(0xffffffff, b1_0, 6);
    uint32_t b2_0 = (uint32_t)sf2;
    uint32_t b2_1 = __shfl_down_sync(0xffffffff, b2_0, 2);
    uint32_t b2_2 = __shfl_down_sync(0xffffffff, b2_0, 4);
    uint32_t b2_3 = __shfl_down_sync(0xffffffff, b2_0, 6);
    if ((lane & 7) == 0) {
        int32_t c4 = lane >> 1;
        *reinterpret_cast<uint32_t*>(s_out + nvfp4_sf_offset(row, c4, 12)) = b0_0 | (b0_1 << 8) | (b0_2 << 16) | (b0_3 << 24);
        *reinterpret_cast<uint32_t*>(s_out + nvfp4_sf_offset(row, c4 + 16, 12)) = b1_0 | (b1_1 << 8) | (b1_2 << 16) | (b1_3 << 24);
        *reinterpret_cast<uint32_t*>(s_out + nvfp4_sf_offset(row, c4 + 32, 12)) = b2_0 | (b2_1 << 8) | (b2_2 << 16) | (b2_3 << 24);
    }
}

__device__ __forceinline__ void warp_quant_8_to_fp4(
    const float2 f[4],
    float inv_global_scale,
    uint32_t& packed4_out,
    uint8_t& sf_byte_out) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
    }
    float partner = __shfl_xor_sync(0xffffffff, amax, 1);
    amax = fmaxf(amax, partner);
    float raw_sf = fminf(amax * (1.0f / 6.0f) * inv_global_scale, 448.0f);
    __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(raw_sf);
    float sf_f = (float)sf8;
    float inv_s = (sf_f > 0.0f) ? (inv_global_scale / sf_f) : 0.0f;
    uint8_t p[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = cvt_f32x2_to_fp4x2(f[i].x * inv_s, f[i].y * inv_s);
    }
    packed4_out = *reinterpret_cast<const uint32_t*>(p);
    sf_byte_out = *reinterpret_cast<const uint8_t*>(&sf8);
}

// Zeroes tail scale rows [M, round_up(M, 128)) for n_col_blocks * 4 columns.
__global__ void nvfp4_zero_sf_tail_kernel(
    uint8_t* __restrict__ s_out,
    int64_t M,
    int64_t M_pad,
    int32_t n_col_blocks) {
    int32_t K16_pad = n_col_blocks * 4;
    int64_t tail_rows = M_pad - M;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = tail_rows * K16_pad;
    if (idx < total) {
        int64_t r = M + idx / K16_pad;
        int32_t c = (int32_t)(idx % K16_pad);
        s_out[nvfp4_sf_offset(r, c, n_col_blocks)] = 0;
    }
}

static inline void zero_sf_tail(uint8_t* s_out, int64_t M, int32_t n_col_blocks, cudaStream_t stream) {
    int64_t M_pad = ((M + 127) / 128) * 128;
    if (M_pad > M) {
        int64_t total = (M_pad - M) * (int64_t)(n_col_blocks * 4);
        int blocks = (int)((total + 255) / 256);
        nvfp4_zero_sf_tail_kernel<<<blocks, 256, 0, stream>>>(s_out, M, M_pad, n_col_blocks);
    }
}

// 1D coalesced preshift + RMSNorm + NVFP4 quantize for d=768 (1 warp per row, 8 rows/CTA, 100% coalesced global loads/stores).
// 6-in-1 fused FFN pre-pass: x += add; content = RMSNorm(x)*w; z = content + shift;
// quantize z directly to NVFP4 (out_z_q [rows, 384] + swizzled out_z_s for dense_up + linear out_z_s_linear [rows, 48] for MoE gather);
// AND compute top-2 router from content in registers!
template <bool HAS_ADD>
__global__ void nvfp4_residual_rmsnorm_shift_router_quant_d768_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ router_w,
    const float* __restrict__ shift_logits,
    const float* __restrict__ sel_bias,
    uint8_t* __restrict__ out_z_q,
    uint8_t* __restrict__ out_z_s,
    uint8_t* __restrict__ out_z_s_linear,
    int32_t* __restrict__ chosen_out,
    float* __restrict__ weights_out,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_rw[8 * 96];
    __shared__ uint4 smem_nw[96];
    __shared__ float smem_bias[8];

    int32_t tid = threadIdx.x;
    const uint4* rw_g = reinterpret_cast<const uint4*>(router_w);
    #pragma unroll
    for (int i = tid; i < 8 * 96; i += 256) {
        smem_rw[i] = rw_g[i];
    }
    if (tid < 96) smem_nw[tid] = reinterpret_cast<const uint4*>(norm_w)[tid];
    if (tid < 8) smem_bias[tid] = sel_bias[tid];
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row >= rows) {
        SPECENC_PDL_TRIGGER();
        return;
    }

    uint4 wv0 = smem_nw[lane], wv1 = smem_nw[lane + 32], wv2 = smem_nw[lane + 64];
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
    float2 wf0[4], wf1[4], wf2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wf0[i] = __bfloat1622float2(wb0[i]);
        wf1[i] = __bfloat1622float2(wb1[i]);
        wf2[i] = __bfloat1622float2(wb2[i]);
    }

    int32_t s = (streams == 8) ? (row & 7) : (row % streams);
    uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
    const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);

    uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
    uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
    const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
    const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);

    float2 f0[4], f1[4], f2[4];
    float sum_sq = 0.0f;
    if constexpr (HAS_ADD) {
        const uint4* ap = reinterpret_cast<const uint4*>(add + (int64_t)row * 768);
        uint4 av0 = ap[lane], av1 = ap[lane + 32], av2 = ap[lane + 64];
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
        const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&av2);
        uint4 ux0, ux1, ux2;
        __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
        __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
        __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 x0 = __bfloat1622float2(xb0[i]), d0 = __bfloat1622float2(ab0[i]);
            float2 x1 = __bfloat1622float2(xb1[i]), d1 = __bfloat1622float2(ab1[i]);
            float2 x2 = __bfloat1622float2(xb2[i]), d2 = __bfloat1622float2(ab2[i]);
            uxb0[i] = __float22bfloat162_rn(make_float2(x0.x + d0.x, x0.y + d0.y));
            uxb1[i] = __float22bfloat162_rn(make_float2(x1.x + d1.x, x1.y + d1.y));
            uxb2[i] = __float22bfloat162_rn(make_float2(x2.x + d2.x, x2.y + d2.y));
            f0[i] = __bfloat1622float2(uxb0[i]);
            f1[i] = __bfloat1622float2(uxb1[i]);
            f2[i] = __bfloat1622float2(uxb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        xp[lane] = ux0; xp[lane + 32] = ux1; xp[lane + 64] = ux2;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(xb0[i]);
            f1[i] = __bfloat1622float2(xb1[i]);
            f2[i] = __bfloat1622float2(xb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
    }
    float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);

    __nv_bfloat162 cb0[4], cb1[4], cb2[4];
    float2 z0[4], z1[4], z2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 sh0 = __bfloat1622float2(sb0[i]);
        float2 sh1 = __bfloat1622float2(sb1[i]);
        float2 sh2 = __bfloat1622float2(sb2[i]);
        float2 c0 = make_float2(f0[i].x * scale * wf0[i].x, f0[i].y * scale * wf0[i].y);
        float2 c1 = make_float2(f1[i].x * scale * wf1[i].x, f1[i].y * scale * wf1[i].y);
        float2 c2 = make_float2(f2[i].x * scale * wf2[i].x, f2[i].y * scale * wf2[i].y);
        cb0[i] = __float22bfloat162_rn(c0);
        cb1[i] = __float22bfloat162_rn(c1);
        cb2[i] = __float22bfloat162_rn(c2);
        z0[i] = make_float2(c0.x + sh0.x, c0.y + sh0.y);
        z1[i] = make_float2(c1.x + sh1.x, c1.y + sh1.y);
        z2[i] = make_float2(c2.x + sh2.x, c2.y + sh2.y);
    }
    uint32_t q0, q1, q2;
    uint8_t sf0, sf1, sf2;
    warp_quant_8_to_fp4(z0, inv_global_scale, q0, sf0);
    warp_quant_8_to_fp4(z1, inv_global_scale, q1, sf1);
    warp_quant_8_to_fp4(z2, inv_global_scale, q2, sf2);

    uint32_t* qp = reinterpret_cast<uint32_t*>(out_z_q + (int64_t)row * 384);
    qp[lane] = q0; qp[lane + 32] = q1; qp[lane + 64] = q2;
    {
        uint32_t b0_0 = (uint32_t)sf0;
        uint32_t b0_1 = __shfl_down_sync(0xffffffff, b0_0, 2);
        uint32_t b0_2 = __shfl_down_sync(0xffffffff, b0_0, 4);
        uint32_t b0_3 = __shfl_down_sync(0xffffffff, b0_0, 6);
        uint32_t b1_0 = (uint32_t)sf1;
        uint32_t b1_1 = __shfl_down_sync(0xffffffff, b1_0, 2);
        uint32_t b1_2 = __shfl_down_sync(0xffffffff, b1_0, 4);
        uint32_t b1_3 = __shfl_down_sync(0xffffffff, b1_0, 6);
        uint32_t b2_0 = (uint32_t)sf2;
        uint32_t b2_1 = __shfl_down_sync(0xffffffff, b2_0, 2);
        uint32_t b2_2 = __shfl_down_sync(0xffffffff, b2_0, 4);
        uint32_t b2_3 = __shfl_down_sync(0xffffffff, b2_0, 6);
        if ((lane & 7) == 0) {
            int32_t c4 = lane >> 1;
            uint32_t p0 = b0_0 | (b0_1 << 8) | (b0_2 << 16) | (b0_3 << 24);
            uint32_t p1 = b1_0 | (b1_1 << 8) | (b1_2 << 16) | (b1_3 << 24);
            uint32_t p2 = b2_0 | (b2_1 << 8) | (b2_2 << 16) | (b2_3 << 24);
            *reinterpret_cast<uint32_t*>(out_z_s + nvfp4_sf_offset(row, c4, 12)) = p0;
            *reinterpret_cast<uint32_t*>(out_z_s + nvfp4_sf_offset(row, c4 + 16, 12)) = p1;
            *reinterpret_cast<uint32_t*>(out_z_s + nvfp4_sf_offset(row, c4 + 32, 12)) = p2;
            uint32_t* slp4 = reinterpret_cast<uint32_t*>(out_z_s_linear + (int64_t)row * 48);
            int32_t idx4 = lane >> 3;
            slp4[idx4] = p0;
            slp4[idx4 + 4] = p1;
            slp4[idx4 + 8] = p2;
        }
    }

    float lg[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        uint4 r0 = smem_rw[e * 96 + lane];
        uint4 r1 = smem_rw[e * 96 + lane + 32];
        uint4 r2 = smem_rw[e * 96 + lane + 64];
        const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        __nv_bfloat162 acc = __hmul2(cb0[0], rb0[0]);
        acc = __hfma2(cb1[0], rb1[0], acc);
        acc = __hfma2(cb2[0], rb2[0], acc);
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            acc = __hfma2(cb0[i], rb0[i], acc);
            acc = __hfma2(cb1[i], rb1[i], acc);
            acc = __hfma2(cb2[i], rb2[i], acc);
        }
        float2 af = __bfloat1622float2(acc);
        float dot = af.x + af.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        lg[e] = dot;
    }
    if (lane == 0) {
        const float* sl = shift_logits + s * 8;
        int32_t e0 = 0, e1 = 1;
        float b0 = -1e30f, b1 = -1e30f;
        float v[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = lg[e] + sl[e];
            float sc = v[e] + smem_bias[e];
            if (sc > b0) {
                b1 = b0; e1 = e0;
                b0 = sc; e0 = e;
            } else if (sc > b1) {
                b1 = sc; e1 = e;
            }
        }
        float m2 = fmaxf(v[e0], v[e1]);
        float p0 = expf(v[e0] - m2);
        float p1 = expf(v[e1] - m2);
        float inv_s = 1.0f / (p0 + p1);
        chosen_out[row * 2] = e0;
        chosen_out[row * 2 + 1] = e1;
        weights_out[row * 2] = p0 * inv_s;
        weights_out[row * 2 + 1] = p1 * inv_s;
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_residual_rmsnorm_shift_router_quant_d768(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z_q,
    torch::Tensor out_z_s,
    torch::Tensor out_z_s_linear,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    int64_t streams,
    double inv_global_scale,
    bool has_add,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* x_p = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* a_p = has_add ? reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()) : x_p;
    auto go = [&](auto fn) {
        launch_maybe_pdl(
            fn, dim3(blocks), dim3(256), stream, use_pdl,
            x_p, a_p,
            reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(router_w.data_ptr()),
            shift_logits.data_ptr<float>(),
            sel_bias.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(out_z_q.data_ptr()),
            reinterpret_cast<uint8_t*>(out_z_s.data_ptr()),
            reinterpret_cast<uint8_t*>(out_z_s_linear.data_ptr()),
            chosen_out.data_ptr<int32_t>(),
            weights_out.data_ptr<float>(),
            rows, (int32_t)streams, (float)eps, (float)inv_global_scale);
    };
    if (has_add) go(nvfp4_residual_rmsnorm_shift_router_quant_d768_kernel<true>);
    else go(nvfp4_residual_rmsnorm_shift_router_quant_d768_kernel<false>);
    zero_sf_tail(reinterpret_cast<uint8_t*>(out_z_s.data_ptr()), rows, 12, stream);
}

// Ultra-fast packed gather for already-quantized z_q [rows, 384] + z_s_linear [rows, 48]!
// 1 warp per row (384 bytes = 24 uint4s, 48 scale bytes = 12 uint32s -> 4x less HBM traffic & zero re-quant!).
__global__ void nvfp4_moe_gather_packed_device_d768_kernel(
    const uint8_t* __restrict__ z_q,
    const uint8_t* __restrict__ z_s_linear,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ offs,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int32_t top_k) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t s_start[8];
    __shared__ int32_t s_cnt[8];
    __shared__ int32_t s_pad_start[8];
    __shared__ int32_t s_pad_end[8];
    __shared__ int64_t s_sf_off[8];

    if (threadIdx.x == 0) {
        int32_t prev = 0;
        int32_t pad_run = 0;
        int64_t sf_run = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int32_t end_e = offs[e];
            int32_t cnt = end_e - prev;
            int32_t rb = (cnt > 0) ? ((cnt + 127) >> 7) : 0;
            int32_t pad = rb << 7;
            s_start[e] = prev;
            s_cnt[e] = cnt;
            s_pad_start[e] = pad_run;
            pad_run += pad;
            s_pad_end[e] = pad_run;
            s_sf_off[e] = sf_run;
            sf_run += (int64_t)rb * (12 * 512);
            prev = end_e;
        }
    }
    __syncthreads();

    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t g_pad = blockIdx.x * 8 + warp;
    if (g_pad >= s_pad_end[7]) {
        SPECENC_PDL_TRIGGER();
        return;
    }

    int32_t e = 0;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        if (g_pad >= s_pad_end[j]) e = j + 1;
    }
    int32_t r_loc = g_pad - s_pad_start[e];
    int64_t sf_base = s_sf_off[e];
    if (r_loc < s_cnt[e]) {
        int64_t pos = (int64_t)s_start[e] + r_loc;
        int64_t src_row = (int64_t)(order[pos] / top_k);
        if (lane < 24) {
            reinterpret_cast<uint4*>(q_out + pos * 384)[lane] =
                reinterpret_cast<const uint4*>(z_q + src_row * 384)[lane];
        }
        const uint32_t* sl = reinterpret_cast<const uint32_t*>(z_s_linear + src_row * 48);
        if (lane < 12) {
            int64_t off = sf_base + nvfp4_sf_offset(r_loc, lane * 4, 12);
            *reinterpret_cast<uint32_t*>(s_out + off) = sl[lane];
        }
    } else if (lane < 12) {
        int64_t off = sf_base + nvfp4_sf_offset(r_loc, lane * 4, 12);
        *reinterpret_cast<uint32_t*>(s_out + off) = 0u;
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_moe_gather_packed_device_d768(
    torch::Tensor z_q,
    torch::Tensor z_s_linear,
    torch::Tensor order,
    torch::Tensor offs,
    torch::Tensor q_out,
    torch::Tensor s_out,
    int64_t top_k,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z_q.device());
    int64_t total_rows = order.numel();
    if (total_rows == 0) return;
    int64_t max_pad_rows = total_rows + 8 * 128;
    int blocks = (int)((max_pad_rows + 7) / 8);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_moe_gather_packed_device_d768_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const uint8_t*>(z_q.data_ptr()),
        reinterpret_cast<const uint8_t*>(z_s_linear.data_ptr()),
        order.data_ptr<int32_t>(),
        offs.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        (int32_t)top_k);
}

// Fuses MoE combine (x + dense + w0*y0 + w1*y1) with next block norm_self + shift + NVFP4 quantize!
// Allows dense_dn GEMM to run with beta=0 (18% faster on Blackwell NVFP4) instead of beta=1!
// Fast 100%-coalesced warp-cooperative GELU + NVFP4 quantize for K divisible by 64 (e.g. ffn=3072 -> K16=192, n_col_blocks=48).
// Each thread processes 64 elements (4 consecutive 16-element blocks = 8 uint4 loads -> 1 uint4 x 2 packed FP4 stores + 1 uint32 swizzled scale store)!
// 100%-coalesced 128-bit uint4 SMEM-staged QK-norm + RoPE for head_dim == 96, num_heads == 8.
template <int MODE, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
qknorm_rope_d96_h8_coal_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ logit_scale,
    int32_t streams) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    __shared__ float smem_scale[8];
    __shared__ uint4 smem_row[WARPS][96];

    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_cos[tid] = cos_tbl[(int64_t)tok * 48 + tid];
        smem_sin[tid] = sin_tbl[(int64_t)tok * 48 + tid];
    }
    if constexpr (MODE != 2) {
        if (tid < 8) smem_scale[tid] = expf(logit_scale[tid]) * 1.4426950408889634f;
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t wlane = tid & 31;
    int32_t h = wlane >> 2;
    int32_t hlane = wlane & 3;

    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[hlane],     s0 = sptr[hlane];
    float4 c1 = cptr[hlane + 4], s1 = sptr[hlane + 4];
    float4 c2 = cptr[hlane + 8], s2 = sptr[hlane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;
    float q_sc = 1.0f;
    if constexpr (MODE != 2) q_sc = smem_scale[h];

    constexpr int32_t SLOTS = (MODE == 0) ? 3 : ((MODE == 2) ? 2 : 1);
    int64_t tok_base_u4 = (int64_t)tok * streams * SLOTS * 96;
    uint4* sbuf = smem_row[warp];

    auto process_slot = [&](uint4* gptr, bool apply_scale) {
        sbuf[wlane]      = gptr[wlane];
        sbuf[wlane + 32] = gptr[wlane + 32];
        sbuf[wlane + 64] = gptr[wlane + 64];
        __syncwarp();

        uint4* hptr = sbuf + h * 12;
        uint4 v0 = hptr[hlane], v1 = hptr[hlane + 4], v2 = hptr[hlane + 8];
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&v0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&v1);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v2);
        float2 f0[4], f1[4], f2[4];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(b0[i]);
            f1[i] = __bfloat1622float2(b1[i]);
            f2[i] = __bfloat1622float2(b2[i]);
            sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                 + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                 + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
        float inv = rsqrtf(fmaxf(sum, 1e-24f));
        if (apply_scale) inv *= q_sc;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, o0 = f0[i].y * inv;
            b0[i] = __float22bfloat162_rn(make_float2(e0 * cf0[i] - o0 * sf0[i], e0 * sf0[i] + o0 * cf0[i]));
            float e1 = f1[i].x * inv, o1 = f1[i].y * inv;
            b1[i] = __float22bfloat162_rn(make_float2(e1 * cf1[i] - o1 * sf1[i], e1 * sf1[i] + o1 * cf1[i]));
            float e2 = f2[i].x * inv, o2 = f2[i].y * inv;
            b2[i] = __float22bfloat162_rn(make_float2(e2 * cf2[i] - o2 * sf2[i], e2 * sf2[i] + o2 * cf2[i]));
        }
        hptr[hlane] = v0; hptr[hlane + 4] = v1; hptr[hlane + 8] = v2;
        __syncwarp();

        gptr[wlane]      = sbuf[wlane];
        gptr[wlane + 32] = sbuf[wlane + 32];
        gptr[wlane + 64] = sbuf[wlane + 64];
    };

    for (int32_t s = warp; s < streams; s += WARPS) {
        uint4* row_u4 = reinterpret_cast<uint4*>(buf) + tok_base_u4 + (int64_t)s * SLOTS * 96;
        if constexpr (MODE == 0) {
            process_slot(row_u4, true);
            process_slot(row_u4 + 96, false);
        } else if constexpr (MODE == 1) {
            process_slot(row_u4, true);
        } else {
            process_slot(row_u4, false);
        }
    }
    SPECENC_PDL_TRIGGER();
}

// Quantizes a 16-element block (2 uint4 = 16 BF16s) into 8 packed FP4 bytes (uint2) + 1 E4M3 scale byte.
// Also zeros scale padding rows [M, round_up(M, 128)) and padding cols [K16, n_col_blocks*4) so no NaNs leak.
template <bool DO_GELU>
__global__ void nvfp4_quantize_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int64_t M,
    int64_t M_pad,
    int32_t K16,
    int32_t K16_pad,
    int32_t n_col_blocks,
    float inv_global_scale) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_pad = M_pad * (int64_t)K16_pad;
    if (idx < total_pad) {
        int64_t r = idx / K16_pad;
        int32_t c = (int32_t)(idx - r * K16_pad);
        if (r >= M || c >= K16) {
            s_out[nvfp4_sf_offset(r, c, n_col_blocks)] = 0;
        } else {
            int64_t blk = r * K16 + c;
            const uint4* xp = reinterpret_cast<const uint4*>(x) + blk * 2;
            uint4 v0 = xp[0];
            uint4 v1 = xp[1];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 f[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i] = __bfloat1622float2(b0[i]);
                f[i + 4] = __bfloat1622float2(b1[i]);
                if constexpr (DO_GELU) {
                    f[i].x = fast_gelu(f[i].x);
                    f[i].y = fast_gelu(f[i].y);
                    f[i + 4].x = fast_gelu(f[i + 4].x);
                    f[i + 4].y = fast_gelu(f[i + 4].y);
                }
                amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
                amax = fmaxf(amax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
            }
            float raw_sf = fminf(amax * (1.0f / 6.0f) * inv_global_scale, 448.0f);
            __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(raw_sf);
            float sf_f = (float)sf8;
            float inv_s = (sf_f > 0.0f) ? (inv_global_scale / sf_f) : 0.0f;

            uint8_t packed[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                packed[i] = cvt_f32x2_to_fp4x2(f[i].x * inv_s, f[i].y * inv_s);
            }
            reinterpret_cast<uint2*>(q_out)[blk] = *reinterpret_cast<const uint2*>(packed);
            s_out[nvfp4_sf_offset(r, c, n_col_blocks)] = *reinterpret_cast<const uint8_t*>(&sf8);
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_quantize_bf16(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor s_out,
    double inv_global_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    TORCH_CHECK(x.is_contiguous() && q_out.is_contiguous() && s_out.is_contiguous());
    int64_t M = x.size(0), K = x.size(1);
    TORCH_CHECK(K % 16 == 0 && x.scalar_type() == at::kBFloat16);
    if (M == 0) return;
    int32_t K16 = (int32_t)(K / 16);
    int32_t n_col_blocks = (K16 + 3) / 4;
    int32_t K16_pad = n_col_blocks * 4;
    int64_t M_pad = ((M + 127) / 128) * 128;
    int64_t total_pad = M_pad * K16_pad;
    int blocks = (int)((total_pad + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        nvfp4_quantize_bf16_kernel<false>, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(q_out.data_ptr()),
        reinterpret_cast<uint8_t*>(s_out.data_ptr()),
        M, M_pad, K16, K16_pad, n_col_blocks, (float)inv_global_scale);
}

// Per-expert gather + NVFP4 quantize into contiguous q_out [total_rows, K/2] and per-expert aligned s_out.
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp4_algos;
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp4out_algos;
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp4_fp8out_algos;

static bool run_cublaslt_nvfp4_fp8out_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* act_q,
    const void* act_s,
    const void* wt_q,
    const void* wt_s,
    void* d_fp8,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha) {
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    if (cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wt_s, sizeof(wt_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_s, sizeof(act_s));

    cublasLtMatrixLayoutOpaque_t a_buf, b_buf, c_buf, d_buf;
    cublasLtMatrixLayout_t aDesc = &a_buf, bDesc = &b_buf, cDesc = &c_buf, dDesc = &d_buf;
    cublasLtMatrixLayoutInit(aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutInit(bDesc, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutInit(cDesc, CUDA_R_16BF, N, M, N);
    cublasLtMatrixLayoutInit(dDesc, CUDA_R_8F_E4M3, N, M, N);
    // Note: cuBLASLt VEC16_UE4M3 does not support CUDA_R_8F_E4M3 output directly; keep BF16 output
    // and use our fused qknorm_rope_to_fp8_d96 kernel (with top-8 cuBLASLt autotuning on all NVFP4 GEMMs!).

    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, 20, N, K, mb};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto ait = g_fp4_fp8out_algos.find(akey);
        if (ait != g_fp4_fp8out_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    float beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            nullptr, cDesc,
            d_fp8, dDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreference_t pref = &pref_buf;
        cublasLtMatmulPreferenceInit(pref);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, dDesc, pref, 8, heur, &returned);
        if (hst != CUBLAS_STATUS_SUCCESS || returned == 0) return false;
        int best = -1;
        float best_ms = 1e30f;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        for (int i = 0; i < returned; ++i) {
            st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_fp8, dDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(ev0, stream);
            for (int r = 0; r < 3; ++r) {
                cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_fp8, dDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
            }
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            if (ms < best_ms) { best_ms = ms; best = i; }
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        if (best < 0) return false;
        st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_fp8, dDesc, &heur[best].algo, ws, g_lt_ws_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
        std::lock_guard<std::mutex> lock(g_lt_mu);
        g_fp4_fp8out_algos[akey] = heur[best].algo;
    }
    return true;
}

static void run_cublaslt_nvfp4_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* act_q,
    const void* act_s,
    const void* wt_q,
    const void* wt_s,
    const void* c_ptr,
    void* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    float beta,
    bool gelu);

static bool run_cublaslt_nvfp4_fp4out_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* act_q,
    const void* act_s,
    const void* wt_q,
    const void* wt_s,
    void* d_q,
    void* d_s,
    const void* d_scale_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    bool gelu) {
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    if (cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wt_s, sizeof(wt_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_s, sizeof(act_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &d_s, sizeof(d_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &d_scale_ptr, sizeof(d_scale_ptr));
    if (gelu) {
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    }

    cublasLtMatrixLayoutOpaque_t a_buf, b_buf, c_buf, d_buf;
    cublasLtMatrixLayout_t aDesc = &a_buf, bDesc = &b_buf, cDesc = &c_buf, dDesc = &d_buf;
    cublasLtMatrixLayoutInit(aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutInit(bDesc, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutInit(cDesc, CUDA_R_16BF, N, M, N);
    cublasLtMatrixLayoutInit(dDesc, CUDA_R_4F_E2M1, N, M, N);

    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, gelu ? 11 : 10, N, K, mb};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto ait = g_fp4out_algos.find(akey);
        if (ait != g_fp4out_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    float beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            nullptr, cDesc,
            d_q, dDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreference_t pref = &pref_buf;
        cublasLtMatmulPreferenceInit(pref);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        constexpr int MAX_A = 16;
        cublasLtMatmulHeuristicResult_t heur[MAX_A];
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, dDesc, pref, MAX_A, heur, &returned);
        if (hst != CUBLAS_STATUS_SUCCESS || returned == 0) return false;
        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
            std::lock_guard<std::mutex> tlock(g_lt_mu);
            auto ait = g_fp4out_algos.find(akey);
            if (ait != g_fp4out_algos.end()) {
                st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_q, dDesc, &ait->second, ws, g_lt_ws_bytes, stream);
                if (st == CUBLAS_STATUS_SUCCESS) return true;
            }
            float best_ms = 1e30f;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int i = 0; i < returned; ++i) {
                cublasStatus_t tst = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_q, dDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                if (tst != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e0, stream);
                for (int r = 0; r < 2; ++r) {
                    cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_q, dDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = i; }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, nullptr, cDesc, d_q, dDesc, &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
            if (st != CUBLAS_STATUS_SUCCESS) return false;
            g_fp4out_algos[akey] = heur[best_idx].algo;
            return true;
        }
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            nullptr, cDesc,
            d_q, dDesc,
            &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_fp4out_algos[akey] = heur[best_idx].algo;
        }
    }
    return true;
}

void nvfp4_gemm_fp4out_gelu(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor d_q,
    torch::Tensor d_s,
    torch::Tensor d_scale,
    double alpha,
    bool gelu) {
    c10::cuda::CUDAGuard device_guard(a_q.device());
    int64_t M = a_q.size(0);
    int64_t K = a_q.size(1) * 2;
    int64_t N = b_q.size(0);
    if (M == 0 || N == 0) return;
    int dev = a_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    bool ok = run_cublaslt_nvfp4_fp4out_ptr(
        handle, stream, dev, aux.ws[0],
        a_q.data_ptr(), a_s.data_ptr(),
        b_q.data_ptr(), b_s.data_ptr(),
        d_q.data_ptr(), d_s.data_ptr(), d_scale.data_ptr(),
        M, N, K, (float)alpha, gelu);
    TORCH_CHECK(ok, "nvfp4_gemm_fp4out_gelu unsupported for gelu=", gelu, " M=", M, " N=", N, " K=", K);
}

void nvfp4_moe_ffn_fp4out_bf16(
    torch::Tensor z_q,
    torch::Tensor z_s,
    torch::Tensor up_q,
    torch::Tensor up_s,
    std::vector<double> up_alphas,
    torch::Tensor dn_q,
    torch::Tensor dn_s,
    std::vector<double> dn_alphas,
    torch::Tensor y_sorted,
    torch::Tensor d_scale,
    std::vector<int64_t> ends,
    int64_t nstreams) {
    c10::cuda::CUDAGuard device_guard(z_q.device());
    int64_t E = up_q.size(0);
    int64_t ffn = up_q.size(1);
    int64_t d = up_q.size(2) * 2;
    TORCH_CHECK((int64_t)ends.size() == E && (int64_t)up_alphas.size() == E && (int64_t)dn_alphas.size() == E);
    int64_t max_m = 0, prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > max_m) max_m = cnt;
        prev = ends[e];
    }
    if (max_m == 0) return;

    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    int64_t h_rb = (max_m + 127) / 128;
    int64_t h_cb = ((ffn / 16) + 3) / 4;
    int64_t h_sf_stride = h_rb * h_cb * 512;

    int dev = z_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    size_t need_hq = (size_t)ns * max_m * (ffn / 2);
    if (need_hq > aux.hq_bytes) {
        if (aux.hq_buf) cudaFree(aux.hq_buf);
        TORCH_CHECK(cudaMalloc(&aux.hq_buf, need_hq) == cudaSuccess, "cudaMalloc hq_buf failed");
        aux.hq_bytes = need_hq;
    }
    size_t need_hs = (size_t)ns * h_sf_stride;
    if (need_hs > aux.hs_bytes) {
        if (aux.hs_buf) cudaFree(aux.hs_buf);
        TORCH_CHECK(cudaMalloc(&aux.hs_buf, need_hs) == cudaSuccess, "cudaMalloc hs_buf failed");
        aux.hs_bytes = need_hs;
    }

    const uint8_t* zq_base = reinterpret_cast<const uint8_t*>(z_q.data_ptr());
    const uint8_t* zs_base = reinterpret_cast<const uint8_t*>(z_s.data_ptr());
    const uint8_t* upq_base = reinterpret_cast<const uint8_t*>(up_q.data_ptr());
    const uint8_t* ups_base = reinterpret_cast<const uint8_t*>(up_s.data_ptr());
    int64_t up_s_stride = up_s.stride(0);
    const uint8_t* dnq_base = reinterpret_cast<const uint8_t*>(dn_q.data_ptr());
    const uint8_t* dns_base = reinterpret_cast<const uint8_t*>(dn_s.data_ptr());
    int64_t dn_s_stride = dn_s.stride(0);
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());
    uint8_t* hq_base = reinterpret_cast<uint8_t*>(aux.hq_buf);
    uint8_t* hs_base = reinterpret_cast<uint8_t*>(aux.hs_buf);
    const void* ds_ptr = d_scale.data_ptr();

    int32_t d16 = (int32_t)(d / 16);
    int32_t d_cb = (d16 + 3) / 4;

    int64_t starts[8], cnts[8], z_sf_offs[8];
    int64_t z_sf_run = 0;
    prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        starts[e] = prev;
        cnts[e] = cnt;
        z_sf_offs[e] = z_sf_run;
        if (cnt > 0) z_sf_run += ((cnt + 127) / 128) * d_cb * 512;
        prev = ends[e];
    }

    int order_e[8];
    for (int64_t e = 0; e < E; ++e) order_e[e] = (int)e;
    // LPT order: schedule largest experts first onto the lightest stream
    for (int64_t i = 0; i < E; ++i) {
        for (int64_t j = i + 1; j < E; ++j) {
            if (cnts[order_e[j]] > cnts[order_e[i]]) std::swap(order_e[i], order_e[j]);
        }
    }
    int64_t stream_load[4] = {0, 0, 0, 0};

    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) {
            cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
        }
    }
    for (int64_t idx = 0; idx < E; ++idx) {
        int64_t e = order_e[idx];
        int64_t cnt = cnts[e];
        if (cnt > 0) {
            int si = 0;
            for (int i = 1; i < ns; ++i) {
                if (stream_load[i] < stream_load[si]) si = i;
            }
            stream_load[si] += cnt;
            cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
            uint8_t* hq = hq_base + (int64_t)si * max_m * (ffn / 2);
            uint8_t* hs = hs_base + (int64_t)si * h_sf_stride;

            bool ok = run_cublaslt_nvfp4_fp4out_ptr(
                handle, st, dev, aux.ws[si],
                zq_base + starts[e] * (d / 2),
                zs_base + z_sf_offs[e],
                upq_base + e * ffn * (d / 2),
                ups_base + e * up_s_stride,
                hq, hs, ds_ptr,
                cnt, ffn, d, (float)up_alphas[e], true);
            TORCH_CHECK(ok, "nvfp4_moe_ffn_fp4out_bf16 failed for expert ", e, " cnt=", cnt);

            run_cublaslt_nvfp4_ptr(
                handle, st, dev, aux.ws[si],
                hq, hs,
                dnq_base + e * d * (ffn / 2),
                dns_base + e * dn_s_stride,
                y_base + starts[e] * d, y_base + starts[e] * d, cnt, d, ffn, (float)dn_alphas[e], 0.0f, false);
        }
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

static void run_cublaslt_nvfp4_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* act_q,
    const void* act_s,
    const void* wt_q,
    const void* wt_s,
    const void* c_ptr,
    void* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    float beta,
    bool gelu) {
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatmulDesc_t desc = &desc_buf;
    TORCH_CHECK(cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "MatmulDescInit failed");
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wt_s, sizeof(wt_s));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_s, sizeof(act_s));
    if (gelu) {
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    }

    cublasLtMatrixLayoutOpaque_t a_buf, b_buf, c_buf;
    cublasLtMatrixLayout_t aDesc = &a_buf, bDesc = &b_buf, cDesc = &c_buf;
    cublasLtMatrixLayoutInit(aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutInit(bDesc, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutInit(cDesc, CUDA_R_16BF, N, M, N);

    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, (gelu ? 2 : 0) + (beta != 0.0f ? 1 : 0), N, K, mb};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto ait = g_fp4_algos.find(akey);
        if (ait != g_fp4_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            c_ptr, cDesc,
            out_ptr, cDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceOpaque_t pref_buf;
        cublasLtMatmulPreference_t pref = &pref_buf;
        cublasLtMatmulPreferenceInit(pref);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        if (M == 0 || N == 0) return;
        constexpr int MAX_A = 16;
        cublasLtMatmulHeuristicResult_t heur[MAX_A];
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, cDesc, pref, MAX_A, heur, &returned);
        TORCH_CHECK(hst == CUBLAS_STATUS_SUCCESS && returned > 0, "NVFP4 cublasLtMatmulAlgoGetHeuristic failed: status=", (int)hst, " returned=", returned, " M=", M, " N=", N, " K=", K, " gelu=", gelu);
        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
            std::lock_guard<std::mutex> tlock(g_lt_mu);
            auto ait = g_fp4_algos.find(akey);
            if (ait != g_fp4_algos.end()) {
                st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, c_ptr, cDesc, out_ptr, cDesc, &ait->second, ws, g_lt_ws_bytes, stream);
                if (st == CUBLAS_STATUS_SUCCESS) return;
            }
            void* tune_out = out_ptr;
            void* tmp_out = nullptr;
            if (beta != 0.0f && c_ptr == out_ptr) {
                if (cudaMalloc(&tmp_out, (size_t)M * N * sizeof(__nv_bfloat16)) == cudaSuccess) {
                    tune_out = tmp_out;
                }
            }
            if (beta == 0.0f || c_ptr != tune_out) {
                float best_ms = 1e30f;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                for (int i = 0; i < returned; ++i) {
                    cublasStatus_t tst = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, c_ptr, cDesc, tune_out, cDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                    if (tst != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(e0, stream);
                    for (int r = 0; r < 2; ++r) {
                        cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, c_ptr, cDesc, tune_out, cDesc, &heur[i].algo, ws, g_lt_ws_bytes, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 1e30f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) { best_ms = ms; best_idx = i; }
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
            if (tmp_out) cudaFree(tmp_out);
            st = cublasLtMatmul(handle, desc, &alpha, wt_q, aDesc, act_q, bDesc, &beta, c_ptr, cDesc, out_ptr, cDesc, &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
            TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "NVFP4 cublasLtMatmul failed: status=", (int)st, " M=", M, " N=", N, " K=", K, " gelu=", gelu);
            g_fp4_algos[akey] = heur[best_idx].algo;
            return;
        }
        st = cublasLtMatmul(
            handle, desc, &alpha,
            wt_q, aDesc,
            act_q, bDesc,
            &beta,
            c_ptr, cDesc,
            out_ptr, cDesc,
            &heur[best_idx].algo, ws, g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "NVFP4 cublasLtMatmul failed: status=", (int)st, " M=", M, " N=", N, " K=", K, " gelu=", gelu);
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_fp4_algos[akey] = heur[best_idx].algo;
        }
    }
}

void nvfp4_gemm_bf16(
    torch::Tensor a_q,
    torch::Tensor a_s,
    torch::Tensor b_q,
    torch::Tensor b_s,
    torch::Tensor c_in,
    torch::Tensor out,
    double alpha,
    double beta,
    bool gelu) {
    c10::cuda::CUDAGuard device_guard(a_q.device());
    TORCH_CHECK(a_q.is_contiguous() && a_s.is_contiguous() && b_q.is_contiguous() && b_s.is_contiguous() && c_in.is_contiguous() && out.is_contiguous());
    int64_t M = a_q.size(0);
    int64_t K = a_q.size(1) * 2;
    int64_t N = b_q.size(0);
    if (M == 0 || N == 0) return;
    int dev = a_q.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    run_cublaslt_nvfp4_ptr(
        handle, stream, dev, aux.ws[0],
        a_q.data_ptr(), a_s.data_ptr(),
        b_q.data_ptr(), b_s.data_ptr(),
        c_in.data_ptr(), out.data_ptr(),
        M, N, K, (float)alpha, (float)beta, gelu);
}

__global__ void moe_hist_e8_kernel(
    const int32_t* __restrict__ keys,
    int32_t* __restrict__ block_counts,
    int32_t N,
    int32_t nblocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t s_cnt[8][8];
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t base = blockIdx.x * 1024 + warp * 128;
    int32_t c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int32_t idx = base + it * 32 + lane;
        int32_t k = (idx < N) ? keys[idx] : -1;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned mask = __ballot_sync(0xffffffff, k == e);
            c[e] += __popc(mask);
        }
    }
    if (lane < 8) s_cnt[warp][lane] = c[lane];
    __syncthreads();
    if (threadIdx.x < 8) {
        int32_t e = threadIdx.x;
        int32_t sum = s_cnt[0][e] + s_cnt[1][e] + s_cnt[2][e] + s_cnt[3][e]
                    + s_cnt[4][e] + s_cnt[5][e] + s_cnt[6][e] + s_cnt[7][e];
        block_counts[e * nblocks + blockIdx.x] = sum;
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void moe_scan_e8_kernel(
    int32_t* __restrict__ block_counts,
    int32_t* __restrict__ cu_base,
    int32_t* __restrict__ offs_out,
    int32_t nblocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t totals[8];
    int32_t e = threadIdx.x;
    if (e < 8) {
        int32_t* row = block_counts + e * nblocks;
        int32_t run = 0;
        for (int32_t b = 0; b < nblocks; ++b) {
            int32_t v = row[b];
            row[b] = run;
            run += v;
        }
        totals[e] = run;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t run = 0;
        for (int e = 0; e < 8; ++e) {
            cu_base[e] = run;
            run += totals[e];
            offs_out[e] = run;
        }
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void moe_scatter_e8_kernel(
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ block_offsets,
    const int32_t* __restrict__ cu_base,
    int32_t* __restrict__ order_out,
    int32_t* __restrict__ inv_order_out,
    int32_t N,
    int32_t nblocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t s_cnt[8][8];
    __shared__ int32_t s_base[8];
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    if (threadIdx.x < 8) {
        s_base[threadIdx.x] = cu_base[threadIdx.x] + block_offsets[threadIdx.x * nblocks + blockIdx.x];
    }
    int32_t base = blockIdx.x * 1024 + warp * 128;
    int32_t ks[4];
    int32_t loc_rank[4];
    int32_t c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned lane_lt = (1u << lane) - 1u;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int32_t idx = base + it * 32 + lane;
        int32_t k = (idx < N) ? keys[idx] : -1;
        ks[it] = k;
        int32_t r = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned mask = __ballot_sync(0xffffffff, k == e);
            if (k == e) r = c[e] + __popc(mask & lane_lt);
            c[e] += __popc(mask);
        }
        loc_rank[it] = r;
    }
    if (lane < 8) s_cnt[warp][lane] = c[lane];
    __syncthreads();
    if (threadIdx.x < 8) {
        int32_t e = threadIdx.x;
        int32_t run = s_base[e];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int32_t v = s_cnt[w][e];
            s_cnt[w][e] = run;
            run += v;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int32_t idx = base + it * 32 + lane;
        int32_t k = ks[it];
        if (k >= 0) {
            int32_t dst = s_cnt[warp][k] + loc_rank[it];
            order_out[dst] = idx;
            inv_order_out[idx] = dst;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void nvfp4_moe_dispatch_e8(
    torch::Tensor chosen,
    torch::Tensor offs_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(chosen.device());
    int32_t N = (int32_t)chosen.numel();
    if (N == 0) return;
    int32_t nblocks = (N + 1023) / 1024;
    int dev = chosen.device().index();
    AuxStreams& aux = get_tl_aux(dev);
    size_t need = (size_t)(8 * nblocks + 8) * sizeof(int32_t);
    if (need > aux.disp_bytes) {
        if (aux.disp_buf) cudaFree(aux.disp_buf);
        TORCH_CHECK(cudaMalloc(&aux.disp_buf, need) == cudaSuccess, "cudaMalloc disp_buf failed");
        aux.disp_bytes = need;
    }
    int32_t* blk_cnt = reinterpret_cast<int32_t*>(aux.disp_buf);
    int32_t* cu_base = blk_cnt + 8 * nblocks;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(moe_hist_e8_kernel, dim3(nblocks), dim3(256), stream, use_pdl,
        chosen.data_ptr<int32_t>(), blk_cnt, N, nblocks);
    launch_maybe_pdl(moe_scan_e8_kernel, dim3(1), dim3(32), stream, use_pdl,
        blk_cnt, cu_base, offs_out.data_ptr<int32_t>(), nblocks);
    launch_maybe_pdl(moe_scatter_e8_kernel, dim3(nblocks), dim3(256), stream, use_pdl,
        chosen.data_ptr<int32_t>(), blk_cnt, cu_base,
        order_out.data_ptr<int32_t>(), inv_order_out.data_ptr<int32_t>(), N, nblocks);
}

// 100%-coalesced 128-bit uint4 SMEM-staged QK-norm + RoPE -> FP8 E4M3!
// Each warp loads/stores 768 BF16s (96 uint4s) -> 768 FP8s (48 uint4s) in 100% coalesced 128-bit transactions via SMEM!
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp8_bmm_algos;

static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_fp4_bmm_algos;

// Fast FP8 attention front-end helpers for NVFP4 trunk (SM89+/SM100+/SM120 portable):
// Avoids 2-byte BF16 QKV round-trip by emitting FP8 directly from norm/combine -> FP8->FP8 QKV GEMM
// -> zero-SMEM FP8 QK-norm/RoPE -> 4-warp BM=64xBN=64 TMA FP8 attention -> fused NVFP4 output!
__device__ __forceinline__ uint32_t nv4_pack4_fp8(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 lo(make_float2(a, b));
    __nv_fp8x2_e4m3 hi(make_float2(c, d));
    return (uint32_t)(*reinterpret_cast<const uint16_t*>(&lo)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&hi)) << 16);
}

__device__ __forceinline__ uint2 nv4_pack8_fp8(const float2 f[4], float inv_s) {
    return make_uint2(
        nv4_pack4_fp8(f[0].x * inv_s, f[0].y * inv_s, f[1].x * inv_s, f[1].y * inv_s),
        nv4_pack4_fp8(f[2].x * inv_s, f[2].y * inv_s, f[3].x * inv_s, f[3].y * inv_s));
}

__device__ __forceinline__ void nv4_unpack8_fp8(uint2 v, float2 f[4]) {
    uint16_t u0 = (uint16_t)(v.x & 0xffffu);
    uint16_t u1 = (uint16_t)(v.x >> 16);
    uint16_t u2 = (uint16_t)(v.y & 0xffffu);
    uint16_t u3 = (uint16_t)(v.y >> 16);
    f[0] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u0));
    f[1] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u1));
    f[2] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u2));
    f[3] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u3));
}

#else

void nvfp4_quantize_bf16(torch::Tensor, torch::Tensor, torch::Tensor, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_gemm_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_gemm_fp4out_gelu(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_dispatch_e8(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_ffn_fp4out_bf16(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, torch::Tensor, std::vector<double>, torch::Tensor, torch::Tensor, std::vector<int64_t>, int64_t) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_residual_rmsnorm_shift_router_quant_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, double, bool, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
void nvfp4_moe_gather_packed_device_d768(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool) {
    TORCH_CHECK(false, "NVFP4 requires CUDA 12.8+");
}
#endif
"""


def pdl_enabled(device: torch.device) -> bool:
    if os.environ.get("SPECENC_ENABLE_PDL", "0") != "1":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 9


def get_nvfp4_ops():
    global _MOD, _FAILED
    if _MOD is not None:
        return _MOD
    if _FAILED or not torch.cuda.is_available():
        return None
    with _LOCK:
        if _MOD is not None:
            return _MOD
        if _FAILED:
            return None
        try:
            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            cuda_flags = ["-O3", "--use_fast_math"]
            if major >= 10:
                arch_f = f"{major}{minor}a"
                cuda_flags.append(f"-gencode=arch=compute_{arch_f},code=sm_{arch_f}")
            _MOD = load_inline(
                name="specenc_nvfp4_ops_clean2",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "nvfp4_quantize_bf16",
                    "nvfp4_gemm_bf16",
                    "nvfp4_gemm_fp4out_gelu",
                    "nvfp4_moe_dispatch_e8",
                    "nvfp4_moe_ffn_fp4out_bf16",
                    "nvfp4_residual_rmsnorm_shift_router_quant_d768",
                    "nvfp4_moe_gather_packed_device_d768",
                ],
                extra_cuda_cflags=cuda_flags,
                extra_ldflags=["-lcublasLt"],
                verbose=False,
            )
        except Exception as exc:
            import sys

            print(f"[specenc._cuda_ops_nvfp4] JIT compile failed: {exc}", file=sys.stderr, flush=True)
            _FAILED = True
            return None
    return _MOD
