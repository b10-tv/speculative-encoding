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

void expand_init_norm_d768_fp8_s(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool use_pdl);
void preshift_rmsnorm_d768_fp8_s(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool use_pdl);
void residual_rmsnorm_shift_d768_fp8_s(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_add,
    bool use_pdl);
void moe_combine_next_norm_d768_fp8_s(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor residual,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_next_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_residual,
    bool use_pdl);
void residual_rmsnorm_shift_router_d768_fp8_s(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z_fp8,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_add,
    bool use_pdl);
void moe_gather_fp8(
    torch::Tensor z_fp8,
    torch::Tensor order,
    torch::Tensor out_fp8,
    int64_t top_k,
    bool use_pdl);
void cublaslt_fp8_gemm_s(
    torch::Tensor a_fp8,
    torch::Tensor b_t_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out,
    torch::Tensor scale_d,
    torch::Tensor c_bf16,
    bool gelu,
    bool fp8_out,
    bool has_c,
    bool fast_accum);
void moe_cublaslt_ffn_fp8_s(
    torch::Tensor z_sorted_fp8,
    torch::Tensor scale_z,
    torch::Tensor up_t_fp8,
    torch::Tensor up_scale,
    torch::Tensor down_t_fp8,
    torch::Tensor down_scale,
    torch::Tensor scale_h_d,
    torch::Tensor scale_h_a,
    torch::Tensor h_fp8_buf,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    int64_t nstreams,
    bool fast_accum);
void dispatch_meta_e8_cuda(
    torch::Tensor keys,
    torch::Tensor offs_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl);
void cublaslt_fp8_bmm_s(
    torch::Tensor a_fp8,
    torch::Tensor b_t_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out_bf16,
    bool fast_accum);
void depth_readout_unit_rms_fp8_s(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    bool use_pdl);
void qknorm_rope_inplace_fp8(
    torch::Tensor buf_fp8,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t streams,
    int64_t num_heads,
    int64_t head_dim,
    int64_t mode,
    bool use_pdl);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
// Fast templated uint4 kernel for head_dim == 96 with SMEM cos/sin (1 CTA per token, zero division!).
// Fast shared-memory depth readout + unit RMSNorm for D == 768, S <= 16:
// 1 CTA per token t, loads states[t, 0..S-1, 0..767] once into SMEM, 8 warps compute all L layers!
// Vectorized 16-byte uint4 KV epilogue + K-norm + half-split RoPE + direct [L, 2, H+T, kv_heads, 128] store.
// 64 threads (2 warps) per (l, t): 8 threads per KV head (8 BF16 = 1 uint4 per half), 100% 128-bit coalesced!
// Warp-per-token (4 tokens/CTA) KV epilogue + K-norm + RoPE + direct store for head_dim=128, r_dim=768.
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
// ---- FP8 (E4M3) fused quantization & cuBLASLt scalar GEMM kernels ----

__device__ __forceinline__ uint32_t pack4_fp8_e4m3(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 lo(make_float2(a, b));
    __nv_fp8x2_e4m3 hi(make_float2(c, d));
    uint16_t u0 = *reinterpret_cast<const uint16_t*>(&lo);
    uint16_t u1 = *reinterpret_cast<const uint16_t*>(&hi);
    return (uint32_t)u0 | ((uint32_t)u1 << 16);
}

__device__ __forceinline__ uint2 pack8_fp8_e4m3(const float2 f[4], float inv_s) {
    uint32_t w0 = pack4_fp8_e4m3(f[0].x * inv_s, f[0].y * inv_s, f[1].x * inv_s, f[1].y * inv_s);
    uint32_t w1 = pack4_fp8_e4m3(f[2].x * inv_s, f[2].y * inv_s, f[3].x * inv_s, f[3].y * inv_s);
    return make_uint2(w0, w1);
}

__global__ void expand_init_norm_d768_fp8_s_kernel(
    const __nv_bfloat16* __restrict__ start_tok,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out_x,
    uint8_t* __restrict__ out_fp8,
    int32_t tokens,
    int32_t streams,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t t = blockIdx.x * 8 + warp;
    if (t < tokens) {
        const uint4* tp = reinterpret_cast<const uint4*>(start_tok + (int64_t)t * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
        uint4 xv0 = tp[lane], xv1 = tp[lane + 32], xv2 = tp[lane + 64];
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f0[i] = __bfloat1622float2(xb0[i]);
            f1[i] = __bfloat1622float2(xb1[i]);
            f2[i] = __bfloat1622float2(xb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        float2 n0[4], n1[4], n2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]);
            n0[i] = make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y);
            n1[i] = make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y);
            n2[i] = make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y);
        }
        for (int32_t s = 0; s < streams; ++s) {
            int64_t row = (int64_t)t * streams + s;
            uint4* oxp = reinterpret_cast<uint4*>(out_x + row * 768);
            oxp[lane] = xv0;
            oxp[lane + 32] = xv1;
            oxp[lane + 64] = xv2;

            const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
            uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
            const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
            const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
            const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
            float2 o0[4], o1[4], o2[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 sh0 = __bfloat1622float2(sb0[i]);
                float2 sh1 = __bfloat1622float2(sb1[i]);
                float2 sh2 = __bfloat1622float2(sb2[i]);
                o0[i] = make_float2(n0[i].x + sh0.x, n0[i].y + sh0.y);
                o1[i] = make_float2(n1[i].x + sh1.x, n1[i].y + sh1.y);
                o2[i] = make_float2(n2[i].x + sh2.x, n2[i].y + sh2.y);
            }
            uint2* ofp = reinterpret_cast<uint2*>(out_fp8) + row * 96;
            ofp[lane]      = pack8_fp8_e4m3(o0, inv_scale);
            ofp[lane + 32] = pack8_fp8_e4m3(o1, inv_scale);
            ofp[lane + 64] = pack8_fp8_e4m3(o2, inv_scale);
        }
    }
    SPECENC_PDL_TRIGGER();
}

void expand_init_norm_d768_fp8_s(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(start_tok.device());
    int32_t tokens = (int32_t)(start_tok.numel() / 768);
    if (tokens == 0) return;
    int blocks = (tokens + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        expand_init_norm_d768_fp8_s_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(start_tok.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        tokens, (int32_t)streams, (float)eps, (float)inv_scale);
}

// 1D coalesced preshift RMSNorm -> FP8 with Granlund-Montgomery div-free stream index + direct uint2 writes!
__global__ void preshift_rmsnorm_d768_fp8_s_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ out_fp8,
    int32_t rows,
    uint32_t streams,
    uint32_t gm_magic,
    uint32_t gm_shift,
    bool is_pow2,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        uint32_t s;
        if (is_pow2) {
            s = (uint32_t)row & (streams - 1u);
        } else {
            uint32_t u = (uint32_t)row;
            uint32_t t = __umulhi(u, gm_magic);
            uint32_t q = (t + ((u - t) >> 1)) >> gm_shift;
            s = u - q * streams;
        }
        const uint4* xp = reinterpret_cast<const uint4*>(x + (int64_t)row * 768);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);

        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a0 = __bfloat1622float2(xb0[i]), b0 = __bfloat1622float2(sb0[i]);
            float2 a1 = __bfloat1622float2(xb1[i]), b1 = __bfloat1622float2(sb1[i]);
            float2 a2 = __bfloat1622float2(xb2[i]), b2 = __bfloat1622float2(sb2[i]);
            f0[i] = make_float2(a0.x + b0.x, a0.y + b0.y);
            f1[i] = make_float2(a1.x + b1.x, a1.y + b1.y);
            f2[i] = make_float2(a2.x + b2.x, a2.y + b2.y);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps) * inv_scale;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]);
            f0[i] = make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y);
            f1[i] = make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y);
            f2[i] = make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y);
        }
        uint2* op2 = reinterpret_cast<uint2*>(out_fp8) + (int64_t)row * 96;
        op2[lane]      = pack8_fp8_e4m3(f0, 1.0f);
        op2[lane + 32] = pack8_fp8_e4m3(f1, 1.0f);
        op2[lane + 64] = pack8_fp8_e4m3(f2, 1.0f);
    }
    SPECENC_PDL_TRIGGER();
}

void preshift_rmsnorm_d768_fp8_s(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    uint32_t d = (uint32_t)streams;
    bool is_pow2 = (d & (d - 1u)) == 0;
    uint32_t gm_magic = 0, gm_shift = 0;
    if (!is_pow2) {
        uint32_t l = 0, v = d - 1u;
        while (v > 0) { v >>= 1; l++; }
        gm_magic = (uint32_t)(((1ULL << (32 + l)) + d - 1ULL) / d - (1ULL << 32));
        gm_shift = l - 1u;
    }
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        preshift_rmsnorm_d768_fp8_s_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        rows, d, gm_magic, gm_shift, is_pow2, (float)eps, (float)inv_scale);
}

__device__ __forceinline__ uint4 pack16_fp8_e4m3_two_rows(const float2 a[4], const float2 b[4], float inv_s) {
    uint2 lo = pack8_fp8_e4m3(a, inv_s);
    uint2 hi = pack8_fp8_e4m3(b, inv_s);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// Fast 16-byte coalesced uint4 scatter-write FP8 helper (unused, kept minimal).
// 128-bit coalesced SMEM-staged residual + RMSNorm + shift -> FP8 (1 warp per row, 48 uint4 writes vs 96 uint2!)
template <bool HAS_ADD>
__global__ void residual_rmsnorm_shift_d768_fp8_s_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    uint8_t* __restrict__ out_fp8,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_out[8][48];  // 6 KB: 8 warps x 768 bytes
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = (streams == 8) ? (row & 7) : (row % streams);
        uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);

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
            xp[lane] = ux0;
            xp[lane + 32] = ux1;
            xp[lane + 64] = ux2;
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
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);

        float2 o0[4], o1[4], o2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            o0[i] = make_float2(f0[i].x * scale * w0.x + sh0.x, f0[i].y * scale * w0.y + sh0.y);
            o1[i] = make_float2(f1[i].x * scale * w1.x + sh1.x, f1[i].y * scale * w1.y + sh1.y);
            o2[i] = make_float2(f2[i].x * scale * w2.x + sh2.x, f2[i].y * scale * w2.y + sh2.y);
        }
        uint2* s2 = reinterpret_cast<uint2*>(smem_out[warp]);
        s2[lane]      = pack8_fp8_e4m3(o0, inv_scale);
        s2[lane + 32] = pack8_fp8_e4m3(o1, inv_scale);
        s2[lane + 64] = pack8_fp8_e4m3(o2, inv_scale);
        __syncwarp();
        uint4* ofp4 = reinterpret_cast<uint4*>(out_fp8) + (int64_t)row * 48;
        ofp4[lane] = smem_out[warp][lane];
        if (lane < 16) ofp4[lane + 32] = smem_out[warp][lane + 32];
    }
    SPECENC_PDL_TRIGGER();
}

void residual_rmsnorm_shift_d768_fp8_s(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_add,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* x_ptr = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* a_ptr = has_add ? reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()) : x_ptr;
    const __nv_bfloat16* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
    const __nv_bfloat16* s_ptr = reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr());
    uint8_t* of_ptr = reinterpret_cast<uint8_t*>(out_fp8.data_ptr());
    if (has_add) {
        launch_maybe_pdl(
            residual_rmsnorm_shift_d768_fp8_s_kernel<true>, dim3(blocks), dim3(256), stream, use_pdl,
            x_ptr, a_ptr, w_ptr, s_ptr, of_ptr, rows, (int32_t)streams, (float)eps, (float)inv_scale);
    } else {
        launch_maybe_pdl(
            residual_rmsnorm_shift_d768_fp8_s_kernel<false>, dim3(blocks), dim3(256), stream, use_pdl,
            x_ptr, a_ptr, w_ptr, s_ptr, of_ptr, rows, (int32_t)streams, (float)eps, (float)inv_scale);
    }
}

template <bool HAS_RES>
__global__ void moe_combine_next_norm_d768_fp8_s_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_shift,
    __nv_bfloat16* __restrict__ out_x,
    uint8_t* __restrict__ out_next_fp8,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_out[8][48];
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = (streams == 8) ? (row & 7) : (row % streams);
        int64_t p0 = (int64_t)inv_order[row * 2];
        int64_t p1 = (int64_t)inv_order[row * 2 + 1];
        float w0 = weights[row * 2];
        float w1 = weights[row * 2 + 1];

        const uint4* y0p = reinterpret_cast<const uint4*>(y_sorted + p0 * 768);
        const uint4* y1p = reinterpret_cast<const uint4*>(y_sorted + p1 * 768);
        const uint4* dp = reinterpret_cast<const uint4*>(dense + (int64_t)row * 768);
        uint4* oxp = reinterpret_cast<uint4*>(out_x + (int64_t)row * 768);

        uint4 a0 = y0p[lane], a1 = y0p[lane + 32], a2 = y0p[lane + 64];
        uint4 b0 = y1p[lane], b1 = y1p[lane + 32], b2 = y1p[lane + 64];
        uint4 d0 = dp[lane],  d1 = dp[lane + 32],  d2 = dp[lane + 64];
        uint4 r0, r1, r2;
        if constexpr (HAS_RES) {
            const uint4* rp = reinterpret_cast<const uint4*>(residual + (int64_t)row * 768);
            r0 = rp[lane]; r1 = rp[lane + 32]; r2 = rp[lane + 64];
        }

        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
        const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
        const __nv_bfloat162* bb0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
        const __nv_bfloat162* bb1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
        const __nv_bfloat162* bb2 = reinterpret_cast<const __nv_bfloat162*>(&b2);
        const __nv_bfloat162* db0 = reinterpret_cast<const __nv_bfloat162*>(&d0);
        const __nv_bfloat162* db1 = reinterpret_cast<const __nv_bfloat162*>(&d1);
        const __nv_bfloat162* db2 = reinterpret_cast<const __nv_bfloat162*>(&d2);
        const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);

        uint4 ux0, ux1, ux2;
        __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
        __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
        __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa0 = __bfloat1622float2(ab0[i]), fb0 = __bfloat1622float2(bb0[i]), fd0 = __bfloat1622float2(db0[i]);
            float2 fa1 = __bfloat1622float2(ab1[i]), fb1 = __bfloat1622float2(bb1[i]), fd1 = __bfloat1622float2(db1[i]);
            float2 fa2 = __bfloat1622float2(ab2[i]), fb2 = __bfloat1622float2(bb2[i]), fd2 = __bfloat1622float2(db2[i]);
            float2 s0 = make_float2(fd0.x + w0 * fa0.x + w1 * fb0.x, fd0.y + w0 * fa0.y + w1 * fb0.y);
            float2 s1 = make_float2(fd1.x + w0 * fa1.x + w1 * fb1.x, fd1.y + w0 * fa1.y + w1 * fb1.y);
            float2 s2 = make_float2(fd2.x + w0 * fa2.x + w1 * fb2.x, fd2.y + w0 * fa2.y + w1 * fb2.y);
            if constexpr (HAS_RES) {
                float2 fr0 = __bfloat1622float2(rb0[i]);
                float2 fr1 = __bfloat1622float2(rb1[i]);
                float2 fr2 = __bfloat1622float2(rb2[i]);
                s0.x += fr0.x; s0.y += fr0.y;
                s1.x += fr1.x; s1.y += fr1.y;
                s2.x += fr2.x; s2.y += fr2.y;
            }
            uxb0[i] = __float22bfloat162_rn(s0);
            uxb1[i] = __float22bfloat162_rn(s1);
            uxb2[i] = __float22bfloat162_rn(s2);
            f0[i] = __bfloat1622float2(uxb0[i]);
            f1[i] = __bfloat1622float2(uxb1[i]);
            f2[i] = __bfloat1622float2(uxb2[i]);
            sum_sq += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                    + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                    + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        oxp[lane] = ux0;
        oxp[lane + 32] = ux1;
        oxp[lane + 64] = ux2;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        const uint4* wp = reinterpret_cast<const uint4*>(next_norm_w);
        const uint4* sp = reinterpret_cast<const uint4*>(next_shift + (int64_t)s * 768);
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);

        float2 o0[4], o1[4], o2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 nw0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 nw1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 nw2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            o0[i] = make_float2(f0[i].x * scale * nw0.x + sh0.x, f0[i].y * scale * nw0.y + sh0.y);
            o1[i] = make_float2(f1[i].x * scale * nw1.x + sh1.x, f1[i].y * scale * nw1.y + sh1.y);
            o2[i] = make_float2(f2[i].x * scale * nw2.x + sh2.x, f2[i].y * scale * nw2.y + sh2.y);
        }
        uint2* s2 = reinterpret_cast<uint2*>(smem_out[warp]);
        s2[lane]      = pack8_fp8_e4m3(o0, inv_scale);
        s2[lane + 32] = pack8_fp8_e4m3(o1, inv_scale);
        s2[lane + 64] = pack8_fp8_e4m3(o2, inv_scale);
        __syncwarp();
        uint4* ofp4 = reinterpret_cast<uint4*>(out_next_fp8) + (int64_t)row * 48;
        ofp4[lane] = smem_out[warp][lane];
        if (lane < 16) ofp4[lane + 32] = smem_out[warp][lane + 32];
    }
    SPECENC_PDL_TRIGGER();
}

void moe_combine_next_norm_d768_fp8_s(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor residual,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_next_fp8,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_residual,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(dense.device());
    int32_t rows = (int32_t)(dense.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* y_p = reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr());
    const int32_t* inv_p = inv_order.data_ptr<int32_t>();
    const float* w_p = weights.data_ptr<float>();
    const __nv_bfloat16* d_p = reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr());
    const __nv_bfloat16* r_p = has_residual ? reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()) : d_p;
    const __nv_bfloat16* nw_p = reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr());
    const __nv_bfloat16* ns_p = reinterpret_cast<const __nv_bfloat16*>(next_shift.data_ptr());
    __nv_bfloat16* ox_p = reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr());
    uint8_t* of_p = reinterpret_cast<uint8_t*>(out_next_fp8.data_ptr());
    if (has_residual) {
        launch_maybe_pdl(
            moe_combine_next_norm_d768_fp8_s_kernel<true>, dim3(blocks), dim3(256), stream, use_pdl,
            y_p, inv_p, w_p, d_p, r_p, nw_p, ns_p, ox_p, of_p, rows, (int32_t)streams, (float)eps, (float)inv_scale);
    } else {
        launch_maybe_pdl(
            moe_combine_next_norm_d768_fp8_s_kernel<false>, dim3(blocks), dim3(256), stream, use_pdl,
            y_p, inv_p, w_p, d_p, r_p, nw_p, ns_p, ox_p, of_p, rows, (int32_t)streams, (float)eps, (float)inv_scale);
    }
}

template <bool HAS_ADD>
__global__ void residual_rmsnorm_shift_router_d768_fp8_s_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ router_w,
    const float* __restrict__ shift_logits,
    const float* __restrict__ sel_bias,
    uint8_t* __restrict__ out_z_fp8,
    int32_t* __restrict__ chosen_out,
    float* __restrict__ weights_out,
    int32_t rows,
    int32_t streams,
    float eps,
    float inv_scale) {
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
    if (tid < 96) {
        smem_nw[tid] = reinterpret_cast<const uint4*>(norm_w)[tid];
    }
    if (tid < 8) {
        smem_bias[tid] = sel_bias[tid];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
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

    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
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
            xp[lane] = ux0;
            xp[lane + 32] = ux1;
            xp[lane + 64] = ux2;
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

        float2 c0[4], c1[4], c2[4];
        float2 z0[4], z1[4], z2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 sh0 = __bfloat1622float2(sb0[i]);
            float2 sh1 = __bfloat1622float2(sb1[i]);
            float2 sh2 = __bfloat1622float2(sb2[i]);
            c0[i] = make_float2(f0[i].x * scale * wf0[i].x, f0[i].y * scale * wf0[i].y);
            c1[i] = make_float2(f1[i].x * scale * wf1[i].x, f1[i].y * scale * wf1[i].y);
            c2[i] = make_float2(f2[i].x * scale * wf2[i].x, f2[i].y * scale * wf2[i].y);
            z0[i] = make_float2(c0[i].x + sh0.x, c0[i].y + sh0.y);
            z1[i] = make_float2(c1[i].x + sh1.x, c1[i].y + sh1.y);
            z2[i] = make_float2(c2[i].x + sh2.x, c2[i].y + sh2.y);
        }
        uint2* ozp2 = reinterpret_cast<uint2*>(out_z_fp8) + (int64_t)row * 96;
        ozp2[lane]      = pack8_fp8_e4m3(z0, inv_scale);
        ozp2[lane + 32] = pack8_fp8_e4m3(z1, inv_scale);
        ozp2[lane + 64] = pack8_fp8_e4m3(z2, inv_scale);

        __nv_bfloat162 cb0[4], cb1[4], cb2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            cb0[i] = __float22bfloat162_rn(c0[i]);
            cb1[i] = __float22bfloat162_rn(c1[i]);
            cb2[i] = __float22bfloat162_rn(c2[i]);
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
                float sc_v = v[e] + smem_bias[e];
                if (sc_v > b0) {
                    b1 = b0; e1 = e0;
                    b0 = sc_v; e0 = e;
                } else if (sc_v > b1) {
                    b1 = sc_v; e1 = e;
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
    }
    SPECENC_PDL_TRIGGER();
}

void residual_rmsnorm_shift_router_d768_fp8_s(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z_fp8,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    double inv_scale,
    int64_t streams,
    bool has_add,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* x_p = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* a_p = has_add ? reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()) : x_p;
    if (has_add) {
        launch_maybe_pdl(
            residual_rmsnorm_shift_router_d768_fp8_s_kernel<true>, dim3(blocks), dim3(256), stream, use_pdl,
            x_p, a_p,
            reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(router_w.data_ptr()),
            shift_logits.data_ptr<float>(),
            sel_bias.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(out_z_fp8.data_ptr()),
            chosen_out.data_ptr<int32_t>(),
            weights_out.data_ptr<float>(),
            rows, (int32_t)streams, (float)eps, (float)inv_scale);
    } else {
        launch_maybe_pdl(
            residual_rmsnorm_shift_router_d768_fp8_s_kernel<false>, dim3(blocks), dim3(256), stream, use_pdl,
            x_p, a_p,
            reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(router_w.data_ptr()),
            shift_logits.data_ptr<float>(),
            sel_bias.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(out_z_fp8.data_ptr()),
            chosen_out.data_ptr<int32_t>(),
            weights_out.data_ptr<float>(),
            rows, (int32_t)streams, (float)eps, (float)inv_scale);
    }
}

__global__ void moe_gather_fp8_kernel(
    const uint8_t* __restrict__ z_fp8,
    const int32_t* __restrict__ order,
    uint8_t* __restrict__ out_fp8,
    int64_t total_rows,
    int32_t width16,
    int32_t top_k) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_vec = total_rows * width16;
    if (idx < total_vec) {
        int64_t pos = idx / width16;
        int32_t col16 = (int32_t)(idx - pos * width16);
        int64_t src_row = (int64_t)(order[pos] / top_k);
        uint4 v = reinterpret_cast<const uint4*>(z_fp8)[src_row * width16 + col16];
        reinterpret_cast<uint4*>(out_fp8)[idx] = v;
    }
    SPECENC_PDL_TRIGGER();
}

// Half-warp (16 threads/row, 3 uint4/thread) zero-division FP8 gather for d=768, top_k=2.
__global__ void moe_gather_d768_tk2_fp8_kernel(
    const uint8_t* __restrict__ z_fp8,
    const int32_t* __restrict__ order,
    uint8_t* __restrict__ out_fp8,
    int64_t total_rows) {
    SPECENC_PDL_WAIT();
    int32_t hw = threadIdx.x >> 4;
    int32_t hl = threadIdx.x & 15;
    int64_t pos = (int64_t)blockIdx.x * 16 + hw;
    if (pos < total_rows) {
        int64_t src_row = (int64_t)(order[pos] >> 1);
        const uint4* sp = reinterpret_cast<const uint4*>(z_fp8) + src_row * 48;
        uint4* dp = reinterpret_cast<uint4*>(out_fp8) + pos * 48;
        uint4 v0 = sp[hl], v1 = sp[hl + 16], v2 = sp[hl + 32];
        dp[hl] = v0;
        dp[hl + 16] = v1;
        dp[hl + 32] = v2;
    }
    SPECENC_PDL_TRIGGER();
}

void moe_gather_fp8(
    torch::Tensor z_fp8,
    torch::Tensor order,
    torch::Tensor out_fp8,
    int64_t top_k,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z_fp8.device());
    TORCH_CHECK(z_fp8.is_contiguous() && order.is_contiguous() && out_fp8.is_contiguous());
    int64_t width = z_fp8.size(1);
    TORCH_CHECK(width % 16 == 0);
    int64_t total_rows = order.numel();
    if (total_rows == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (width == 768 && top_k == 2) {
        int blocks = (int)((total_rows + 15) / 16);
        launch_maybe_pdl(
            moe_gather_d768_tk2_fp8_kernel, dim3(blocks), dim3(256), stream, use_pdl,
            reinterpret_cast<const uint8_t*>(z_fp8.data_ptr()),
            order.data_ptr<int32_t>(),
            reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
            total_rows);
        return;
    }
    int32_t width16 = (int32_t)(width / 16);
    int64_t total_vec = total_rows * width16;
    int threads = 256;
    int blocks = (int)((total_vec + threads - 1) / threads);
    launch_maybe_pdl(
        moe_gather_fp8_kernel, dim3(blocks), dim3(threads), stream, use_pdl,
        reinterpret_cast<const uint8_t*>(z_fp8.data_ptr()),
        order.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        total_rows, width16, (int32_t)top_k);
}

// Persistent thread-local FP8 cuBLASLt descriptor pool (4 stream slots x epilogue key) -> zero per-call DescCreate/Destroy.
static thread_local std::unordered_map<int, cublasLtMatmulDesc_t> tl_fp8_descs;

static cublasLtMatmulDesc_t get_tl_fp8_desc(int dev, int ep_key, bool gelu, bool fast_accum) {
    int key = (dev << 12) | ep_key;
    auto it = tl_fp8_descs.find(key);
    if (it != tl_fp8_descs.end()) return it->second;
    cublasLtMatmulDesc_t desc;
    TORCH_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "MatmulDescCreate failed");
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int8_t fa = fast_accum ? 1 : 0;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
    if (gelu) {
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    }
    tl_fp8_descs.emplace(key, desc);
    return desc;
}

struct Fp8LayoutKey {
    int64_t M, N, K;
    bool fp8_out;
    bool operator==(const Fp8LayoutKey& o) const {
        return M == o.M && N == o.N && K == o.K && fp8_out == o.fp8_out;
    }
};
struct Fp8LayoutHash {
    size_t operator()(const Fp8LayoutKey& k) const {
        size_t h = (size_t)k.M * 1315423911u ^ (size_t)k.N;
        h = h * 1315423911u ^ (size_t)k.K;
        return (h << 1) | (k.fp8_out ? 1u : 0u);
    }
};
struct Fp8Layouts {
    cublasLtMatrixLayout_t aDesc, bDesc, cDesc, dDesc;
};
static thread_local std::unordered_map<Fp8LayoutKey, Fp8Layouts, Fp8LayoutHash> tl_fp8_layouts;

static inline const Fp8Layouts& get_tl_fp8_layouts(int64_t M, int64_t N, int64_t K, bool fp8_out) {
    Fp8LayoutKey key{M, N, K, fp8_out};
    auto it = tl_fp8_layouts.find(key);
    if (it != tl_fp8_layouts.end()) return it->second;
    if (tl_fp8_layouts.size() >= 1024) {
        for (auto& kv : tl_fp8_layouts) {
            cublasLtMatrixLayoutDestroy(kv.second.aDesc);
            cublasLtMatrixLayoutDestroy(kv.second.bDesc);
            cublasLtMatrixLayoutDestroy(kv.second.cDesc);
            cublasLtMatrixLayoutDestroy(kv.second.dDesc);
        }
        tl_fp8_layouts.clear();
    }
    Fp8Layouts l{};
    cublasLtMatrixLayoutCreate(&l.aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&l.bDesc, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&l.cDesc, CUDA_R_16BF, N, M, N);
    cublasLtMatrixLayoutCreate(&l.dDesc, fp8_out ? CUDA_R_8F_E4M3 : CUDA_R_16BF, N, M, N);
    return tl_fp8_layouts.emplace(key, l).first->second;
}

static void run_cublaslt_fp8_scalar_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    int slot_id,
    void* ws,
    const void* a_fp8_ptr,
    const void* b_t_fp8_ptr,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    const float* scale_d_ptr,
    const void* c_bf16_ptr,
    void* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    bool gelu,
    bool fp8_out,
    bool has_c,
    bool fast_accum) {
    int ep_key = 10 + (gelu ? 1 : 0) + (fp8_out ? 2 : 0) + (has_c ? 4 : 0) + (fast_accum ? 8 : 0);
    // Dedicated descriptor per stream slot -> zero per-call descriptor alloc/free and no cross-stream races.
    cublasLtMatmulDesc_t desc = get_tl_fp8_desc(dev, (slot_id << 6) | ep_key, gelu, fast_accum);

    // Col-major: matA = b_t [K, N]^T, matB = a [K, M], matD = out [N, M].
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_a_ptr, sizeof(scale_a_ptr));
    if (fp8_out) {
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &scale_d_ptr, sizeof(scale_d_ptr));
    }

    const Fp8Layouts& ly = get_tl_fp8_layouts(M, N, K, fp8_out);

    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, 100 + ep_key, N, K, mb};
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto ait = g_lt_algos.find(akey);
        if (ait != g_lt_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    float alpha = 1.0f;
    float beta = has_c ? 1.0f : 0.0f;
    const void* c_in = has_c ? c_bf16_ptr : nullptr;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            b_t_fp8_ptr, ly.aDesc,
            a_fp8_ptr, ly.bDesc,
            &beta,
            c_in, ly.cDesc,
            out_ptr, ly.dDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_sz = g_lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        constexpr int MAX_ALGOS = 32;
        cublasLtMatmulHeuristicResult_t heurs[MAX_ALGOS];
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, ly.aDesc, ly.bDesc, ly.cDesc, ly.dDesc, pref, MAX_ALGOS, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        TORCH_CHECK(returned > 0, "FP8 scalar cublasLtMatmulAlgoGetHeuristic returned 0 algos (M=", M, " N=", N, " K=", K, " gelu=", gelu, " fp8_out=", fp8_out, " has_c=", has_c, ")");

        // Pick the fastest among top returned heuristic algorithms once per shape bucket!
        // When has_c && c_in == out_ptr (in-place residual), benchmark into a temporary scratch buffer so C is never corrupted.
        int best_idx = 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
            void* tune_out = out_ptr;
            torch::Tensor tmp_out;
            if (has_c && c_in == out_ptr) {
                tmp_out = torch::empty({M, N}, torch::TensorOptions().device(torch::kCUDA, dev).dtype(fp8_out ? torch::kFloat8_e4m3fn : torch::kBFloat16));
                tune_out = tmp_out.data_ptr();
            }
            float best_ms = 1e30f;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            int limit = std::min(returned, 24);
            for (int i = 0; i < limit; ++i) {
                cublasStatus_t tst = cublasLtMatmul(
                    handle, desc, &alpha,
                    b_t_fp8_ptr, ly.aDesc,
                    a_fp8_ptr, ly.bDesc,
                    &beta,
                    c_in, ly.cDesc,
                    tune_out, ly.dDesc,
                    &heurs[i].algo, ws, g_lt_ws_bytes, stream);
                if (tst != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e0, stream);
                for (int r = 0; r < 3; ++r) {
                    cublasLtMatmul(
                        handle, desc, &alpha,
                        b_t_fp8_ptr, ly.aDesc,
                        a_fp8_ptr, ly.bDesc,
                        &beta,
                        c_in, ly.cDesc,
                        tune_out, ly.dDesc,
                        &heurs[i].algo, ws, g_lt_ws_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) {
                    best_ms = ms;
                    best_idx = i;
                }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        st = cublasLtMatmul(
            handle, desc, &alpha,
            b_t_fp8_ptr, ly.aDesc,
            a_fp8_ptr, ly.bDesc,
            &beta,
            c_in, ly.cDesc,
            out_ptr, ly.dDesc,
            &heurs[best_idx].algo, ws, g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "FP8 scalar cublasLtMatmul failed with status ", (int)st);
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_lt_algos[akey] = heurs[best_idx].algo;
        }
    }
}

void cublaslt_fp8_gemm_s(
    torch::Tensor a_fp8,
    torch::Tensor b_t_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out,
    torch::Tensor scale_d,
    torch::Tensor c_bf16,
    bool gelu,
    bool fp8_out,
    bool has_c,
    bool fast_accum) {
    c10::cuda::CUDAGuard device_guard(a_fp8.device());
    TORCH_CHECK(a_fp8.is_contiguous() && b_t_fp8.is_contiguous() && out.is_contiguous());
    int64_t M = a_fp8.size(0), K = a_fp8.size(1), N = b_t_fp8.size(0);
    if (M == 0 || N == 0) return;
    int dev = a_fp8.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    run_cublaslt_fp8_scalar_ptr(
        handle, stream, dev, 0, aux.ws[0],
        a_fp8.data_ptr(), b_t_fp8.data_ptr(),
        scale_a.data_ptr<float>(), scale_b.data_ptr<float>(),
        fp8_out ? scale_d.data_ptr<float>() : nullptr,
        has_c ? c_bf16.data_ptr() : nullptr,
        out.data_ptr(),
        M, N, K, gelu, fp8_out, has_c, fast_accum);
}

void moe_cublaslt_ffn_fp8_s(
    torch::Tensor z_sorted_fp8,
    torch::Tensor scale_z,
    torch::Tensor up_t_fp8,
    torch::Tensor up_scale,
    torch::Tensor down_t_fp8,
    torch::Tensor down_scale,
    torch::Tensor scale_h_d,
    torch::Tensor scale_h_a,
    torch::Tensor h_fp8_buf,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    int64_t nstreams,
    bool fast_accum) {
    c10::cuda::CUDAGuard device_guard(z_sorted_fp8.device());
    TORCH_CHECK(z_sorted_fp8.is_contiguous() && up_t_fp8.is_contiguous() && down_t_fp8.is_contiguous() && y_sorted.is_contiguous());
    int64_t E = up_t_fp8.size(0);
    int64_t ffn = up_t_fp8.size(1);
    int64_t d = up_t_fp8.size(2);
    TORCH_CHECK((int64_t)ends.size() == E);
    int64_t starts_arr[64], cnts_arr[64];
    int64_t order_e[64];
    int64_t max_m = 0, prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        starts_arr[e] = prev;
        cnts_arr[e] = cnt;
        order_e[e] = e;
        if (cnt > max_m) max_m = cnt;
        prev = ends[e];
    }
    if (max_m == 0) return;

    // LPT scheduling: sort experts descending by row count so the largest experts run first across streams.
    for (int64_t i = 1; i < E; ++i) {
        int64_t key_e = order_e[i];
        int64_t key_c = cnts_arr[key_e];
        int64_t j = i - 1;
        while (j >= 0 && cnts_arr[order_e[j]] < key_c) {
            order_e[j + 1] = order_e[j];
            --j;
        }
        order_e[j + 1] = key_e;
    }

    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    int64_t need_el = (int64_t)ns * max_m * ffn;
    torch::Tensor h_tmp;
    uint8_t* hf_base = nullptr;
    if (h_fp8_buf.numel() >= need_el && h_fp8_buf.is_contiguous()) {
        hf_base = reinterpret_cast<uint8_t*>(h_fp8_buf.data_ptr());
    } else {
        h_tmp = torch::empty({ns, max_m, ffn}, z_sorted_fp8.options());
        hf_base = reinterpret_cast<uint8_t*>(h_tmp.data_ptr());
    }
    int dev = z_sorted_fp8.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    const uint8_t* z_base = reinterpret_cast<const uint8_t*>(z_sorted_fp8.data_ptr());
    const float* sz_ptr = scale_z.data_ptr<float>();
    const uint8_t* up_base = reinterpret_cast<const uint8_t*>(up_t_fp8.data_ptr());
    const float* ups_base = up_scale.data_ptr<float>();
    const uint8_t* dn_base = reinterpret_cast<const uint8_t*>(down_t_fp8.data_ptr());
    const float* dns_base = down_scale.data_ptr<float>();
    const float* shd_ptr = scale_h_d.data_ptr<float>();
    const float* sha_ptr = scale_h_a.data_ptr<float>();
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());

    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) {
            cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
        }
    }
    int64_t load[4] = {0, 0, 0, 0};
    for (int64_t idx = 0; idx < E; ++idx) {
        int64_t e = order_e[idx];
        int64_t cnt = cnts_arr[e];
        if (cnt <= 0) continue;
        int64_t st_row = starts_arr[e];
        int si = 0;
        for (int s = 1; s < ns; ++s) {
            if (load[s] < load[si]) si = s;
        }
        load[si] += cnt;
        cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
        uint8_t* hfp = hf_base + (int64_t)si * max_m * ffn;
        run_cublaslt_fp8_scalar_ptr(
            handle, st, dev, si, aux.ws[si],
            z_base + st_row * d,
            up_base + e * ffn * d,
            sz_ptr,
            ups_base + e * up_scale.stride(0),
            shd_ptr,
            nullptr, hfp,
            cnt, ffn, d, true, true, false, fast_accum);
        run_cublaslt_fp8_scalar_ptr(
            handle, st, dev, si, aux.ws[si],
            hfp,
            dn_base + e * d * ffn,
            sha_ptr,
            dns_base + e * down_scale.stride(0),
            nullptr,
            nullptr, y_base + st_row * d,
            cnt, d, ffn, false, false, false, fast_accum);
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

// Fast 3-kernel CUDA C++ E=8 stable dispatch metadata (replaces 4 Triton + cumsum launches -> ~3x faster!)
__global__ void dispatch_e8_hist_kernel(
    const int32_t* __restrict__ keys,
    int32_t* __restrict__ counts,  // [num_blocks, 8]
    int32_t n,
    int32_t num_blocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t s_cnt[8][8];  // 8 warps x 8 experts
    int32_t tid = threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t base = blockIdx.x * 256 + tid;
    int32_t k = (base < n) ? keys[base] : -1;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        uint32_t m = __ballot_sync(0xffffffff, k == e);
        if (lane == 0) s_cnt[warp][e] = __popc(m);
    }
    __syncthreads();
    if (tid < 8) {
        int32_t sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_cnt[w][tid];
        counts[(int64_t)tid * num_blocks + blockIdx.x] = sum;
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void dispatch_e8_scan_kernel(
    int32_t* __restrict__ counts,  // [8, num_blocks] -> exclusive prefix in-place
    int32_t* __restrict__ cu,      // [9]
    int32_t* __restrict__ offs,    // [8] inclusive ends, or [9] exclusive+total if write_cu9
    int32_t num_blocks,
    bool write_cu9) {
    // 8 warps (256 threads), 1 warp per expert e
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    __shared__ int32_t totals[8];
    int32_t* row = counts + (int64_t)warp * num_blocks;
    int32_t carry = 0;
    for (int32_t base = 0; base < num_blocks; base += 32) {
        int32_t idx = base + lane;
        int32_t v = (idx < num_blocks) ? row[idx] : 0;
        int32_t inc = v;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t n = __shfl_up_sync(0xffffffff, inc, off);
            if (lane >= off) inc += n;
        }
        int32_t exc = carry + (inc - v);
        if (idx < num_blocks) row[idx] = exc;
        carry += __shfl_sync(0xffffffff, inc, 31);
    }
    if (lane == 0) totals[warp] = carry;
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t acc = 0;
        cu[0] = 0;
        if (write_cu9) offs[0] = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc += totals[e];
            cu[e + 1] = acc;
            offs[write_cu9 ? (e + 1) : e] = acc;
        }
    }
}

__global__ void dispatch_e8_scatter_kernel(
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ block_exc,  // [8, num_blocks]
    const int32_t* __restrict__ cu,         // [9]
    int32_t* __restrict__ order,
    int32_t* __restrict__ inv_order,
    int32_t n,
    int32_t num_blocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t s_base[8];
    __shared__ int32_t s_wcnt[8][8];
    int32_t tid = threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    if (tid < 8) {
        s_base[tid] = cu[tid] + block_exc[(int64_t)tid * num_blocks + blockIdx.x];
    }
    int32_t idx = blockIdx.x * 256 + tid;
    int32_t k = (idx < n) ? keys[idx] : -1;
    uint32_t lane_mask = (1u << lane) - 1u;
    int32_t local_rank = 0;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        uint32_t m = __ballot_sync(0xffffffff, k == e);
        if (lane == 0) s_wcnt[warp][e] = __popc(m);
        if (k == e) local_rank = __popc(m & lane_mask);
    }
    __syncthreads();
    if (idx < n) {
        int32_t w_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) w_off += s_wcnt[w][k];
        }
        int32_t dest = s_base[k] + w_off + local_rank;
        order[dest] = idx;
        inv_order[idx] = dest;
    }
    SPECENC_PDL_TRIGGER();
}

void dispatch_meta_e8_cuda(
    torch::Tensor keys,
    torch::Tensor offs_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(keys.device());
    TORCH_CHECK(keys.is_contiguous() && keys.scalar_type() == at::kInt);
    int32_t n = (int32_t)keys.numel();
    if (n == 0) {
        offs_out.zero_();
        return;
    }
    int32_t num_blocks = (n + 255) / 256;
    struct DispatchScratch {
        int32_t* counts = nullptr;
        int32_t* cu = nullptr;
        int32_t cap_blocks = 0;
    };
    static thread_local std::unordered_map<int, DispatchScratch> tl_disp;
    int dev = keys.device().index();
    auto& sc = tl_disp[dev];
    if (sc.cap_blocks < num_blocks) {
        if (sc.counts) cudaFree(sc.counts);
        if (!sc.cu) TORCH_CHECK(cudaMalloc(&sc.cu, 9 * sizeof(int32_t)) == cudaSuccess, "cudaMalloc cu failed");
        TORCH_CHECK(cudaMalloc(&sc.counts, (size_t)8 * num_blocks * sizeof(int32_t)) == cudaSuccess, "cudaMalloc counts failed");
        sc.cap_blocks = num_blocks;
    }
    bool write_cu9 = (offs_out.numel() == 9);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        dispatch_e8_hist_kernel, dim3(num_blocks), dim3(256), stream, use_pdl,
        keys.data_ptr<int32_t>(), sc.counts, n, num_blocks);
    dispatch_e8_scan_kernel<<<1, 256, 0, stream>>>(
        sc.counts, sc.cu, offs_out.data_ptr<int32_t>(), num_blocks, write_cu9);
    launch_maybe_pdl(
        dispatch_e8_scatter_kernel, dim3(num_blocks), dim3(256), stream, use_pdl,
        keys.data_ptr<int32_t>(), sc.counts, sc.cu,
        order_out.data_ptr<int32_t>(), inv_order_out.data_ptr<int32_t>(), n, num_blocks);
}

// Depth readout + unit RMSNorm directly to FP8 E4M3 (for KVWriter FP8 BMM!)
template <int S_MAX>
__global__ void depth_readout_rms_d768_fp8_s_kernel(
    const __nv_bfloat16* __restrict__ states,
    const float* __restrict__ readout,
    uint8_t* __restrict__ out_fp8,
    int32_t T,
    int32_t L,
    int32_t S,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    extern __shared__ uint4 smem_u4[];
    int32_t t = blockIdx.x;
    int32_t tid = threadIdx.x;
    int32_t total_u4 = S * 96;
    const uint4* src = reinterpret_cast<const uint4*>(states + (int64_t)t * S * 768);
    for (int32_t i = tid; i < total_u4; i += blockDim.x) {
        smem_u4[i] = src[i];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    for (int32_t l = warp; l < L; l += 8) {
        float ro[S_MAX];
        #pragma unroll
        for (int s = 0; s < S_MAX; ++s) {
            ro[s] = (s < S) ? readout[l * S + s] : 0.0f;
        }
        float2 acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
        for (int s = 0; s < S; ++s) {
            float w = ro[s];
            uint4 v0 = smem_u4[s * 96 + lane];
            uint4 v1 = smem_u4[s * 96 + lane + 32];
            uint4 v2 = smem_u4[s * 96 + lane + 64];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                float2 f2 = __bfloat1622float2(b2[i]);
                acc0[i].x += w * f0.x; acc0[i].y += w * f0.y;
                acc1[i].x += w * f1.x; acc1[i].y += w * f1.y;
                acc2[i].x += w * f2.x; acc2[i].y += w * f2.y;
            }
        }
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum_sq += acc0[i].x * acc0[i].x + acc0[i].y * acc0[i].y
                    + acc1[i].x * acc1[i].x + acc1[i].y * acc1[i].y
                    + acc2[i].x * acc2[i].x + acc2[i].y * acc2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps) * inv_scale;
        uint2* dst = reinterpret_cast<uint2*>(out_fp8 + ((int64_t)l * T + t) * 768);
        dst[lane]      = pack8_fp8_e4m3(acc0, scale);
        dst[lane + 32] = pack8_fp8_e4m3(acc1, scale);
        dst[lane + 64] = pack8_fp8_e4m3(acc2, scale);
    }
    SPECENC_PDL_TRIGGER();
}

// Specialized unrolled S==8 depth readout + unit RMSNorm directly to FP8 E4M3 (for KVWriter FP8 BMM!)
__global__ void depth_readout_rms_d768_s8_fp8_s_kernel(
    const __nv_bfloat16* __restrict__ states,
    const float* __restrict__ readout,
    uint8_t* __restrict__ out_fp8,
    int32_t T,
    int32_t L,
    float eps,
    float inv_scale) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_u4[8 * 96];  // 12 KB
    int32_t t = blockIdx.x;
    int32_t tid = threadIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(states + (int64_t)t * 8 * 768);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        smem_u4[i * 256 + tid] = src[i * 256 + tid];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    for (int32_t l = warp; l < L; l += 8) {
        const float* ro = readout + l * 8;
        float2 acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float w = ro[s];
            uint4 v0 = smem_u4[s * 96 + lane];
            uint4 v1 = smem_u4[s * 96 + lane + 32];
            uint4 v2 = smem_u4[s * 96 + lane + 64];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                float2 f2 = __bfloat1622float2(b2[i]);
                acc0[i].x += w * f0.x; acc0[i].y += w * f0.y;
                acc1[i].x += w * f1.x; acc1[i].y += w * f1.y;
                acc2[i].x += w * f2.x; acc2[i].y += w * f2.y;
            }
        }
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum_sq += acc0[i].x * acc0[i].x + acc0[i].y * acc0[i].y
                    + acc1[i].x * acc1[i].x + acc1[i].y * acc1[i].y
                    + acc2[i].x * acc2[i].x + acc2[i].y * acc2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps) * inv_scale;
        uint2* dst = reinterpret_cast<uint2*>(out_fp8 + ((int64_t)l * T + t) * 768);
        dst[lane]      = pack8_fp8_e4m3(acc0, scale);
        dst[lane + 32] = pack8_fp8_e4m3(acc1, scale);
        dst[lane + 64] = pack8_fp8_e4m3(acc2, scale);
    }
    SPECENC_PDL_TRIGGER();
}

void depth_readout_unit_rms_fp8_s(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor out_fp8,
    double eps,
    double inv_scale,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(states.device());
    int32_t T = (int32_t)states.size(0);
    int32_t S = (int32_t)states.size(1);
    int32_t D = (int32_t)states.size(2);
    int32_t L = (int32_t)out_fp8.size(0);
    TORCH_CHECK(D == 768 && S <= 16 && states.is_contiguous() && out_fp8.is_contiguous());
    if (T == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (S == 8) {
        launch_maybe_pdl(
            depth_readout_rms_d768_s8_fp8_s_kernel, dim3(T), dim3(256), stream, use_pdl,
            reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
            readout.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
            T, L, (float)eps, (float)inv_scale);
        return;
    }
    size_t smem = (size_t)S * 96 * sizeof(uint4);
    depth_readout_rms_d768_fp8_s_kernel<16><<<T, 256, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
        readout.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        T, L, S, (float)eps, (float)inv_scale);
}

// Batched FP8 GEMM via cuBLASLt strided batch (or per-batch loop if per-layer weight scales are used):
// a_fp8: [L, M, K], b_t_fp8: [L, N, K], scale_a: [1], scale_b: [1] (or [L]), out_bf16: [L, M, N].
void cublaslt_fp8_bmm_s(
    torch::Tensor a_fp8,
    torch::Tensor b_t_fp8,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    torch::Tensor out_bf16,
    bool fast_accum) {
    c10::cuda::CUDAGuard device_guard(a_fp8.device());
    TORCH_CHECK(a_fp8.is_contiguous() && b_t_fp8.is_contiguous() && out_bf16.is_contiguous());
    int64_t L = a_fp8.size(0), M = a_fp8.size(1), K = a_fp8.size(2), N = b_t_fp8.size(1);
    if (L == 0 || M == 0 || N == 0) return;
    int dev = a_fp8.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);

    if (scale_b.numel() == 1) {
        int ep_key = 50 + (fast_accum ? 1 : 0);
        cublasLtMatmulDesc_t desc = get_tl_fp8_desc(dev, ep_key, false, fast_accum);
        const float* sa_p = scale_a.data_ptr<float>();
        const float* sb_p = scale_b.data_ptr<float>();
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb_p, sizeof(sb_p));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa_p, sizeof(sa_p));

        cublasLtMatrixLayout_t aDesc, bDesc, cDesc, dDesc;
        cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N, M, N);
        cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_16BF, N, M, N);
        int32_t bc = (int32_t)L;
        int64_t sa_stride = N * K, sb_stride = M * K, sc_stride = M * N;
        cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(dDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa_stride, sizeof(sa_stride));
        cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb_stride, sizeof(sb_stride));
        cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc_stride, sizeof(sc_stride));
        cublasLtMatrixLayoutSetAttribute(dDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc_stride, sizeof(sc_stride));

        int64_t mb = bucket_m(M);
        AlgoKey akey{dev, 200 + ep_key, N, K, mb};
        cublasLtMatmulAlgo_t algo;
        bool have_algo = false;
        {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            auto ait = g_lt_algos.find(akey);
            if (ait != g_lt_algos.end()) {
                algo = ait->second;
                have_algo = true;
            }
        }
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
        if (have_algo) {
            st = cublasLtMatmul(
                handle, desc, &alpha,
                b_t_fp8.data_ptr(), aDesc,
                a_fp8.data_ptr(), bDesc,
                &beta,
                nullptr, cDesc,
                out_bf16.data_ptr(), dDesc,
                &algo, aux.ws[0], g_lt_ws_bytes, stream);
        }
        if (st != CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t ws_sz = g_lt_ws_bytes;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
            constexpr int MAX_ALGOS = 16;
            cublasLtMatmulHeuristicResult_t heurs[MAX_ALGOS];
            int returned = 0;
            cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, dDesc, pref, MAX_ALGOS, heurs, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            TORCH_CHECK(returned > 0, "FP8 batched cublasLtMatmulAlgoGetHeuristic returned 0 algos");
            int best_idx = 0;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(stream, &cap_st);
            if (returned > 1 && cap_st == cudaStreamCaptureStatusNone) {
                float best_ms = 1e30f;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                int limit = std::min(returned, 8);
                for (int i = 0; i < limit; ++i) {
                    cublasStatus_t tst = cublasLtMatmul(
                        handle, desc, &alpha,
                        b_t_fp8.data_ptr(), aDesc,
                        a_fp8.data_ptr(), bDesc,
                        &beta,
                        nullptr, cDesc,
                        out_bf16.data_ptr(), dDesc,
                        &heurs[i].algo, aux.ws[0], g_lt_ws_bytes, stream);
                    if (tst != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(e0, stream);
                    for (int r = 0; r < 3; ++r) {
                        cublasLtMatmul(
                            handle, desc, &alpha,
                            b_t_fp8.data_ptr(), aDesc,
                            a_fp8.data_ptr(), bDesc,
                            &beta,
                            nullptr, cDesc,
                            out_bf16.data_ptr(), dDesc,
                            &heurs[i].algo, aux.ws[0], g_lt_ws_bytes, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 1e30f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                    }
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
            st = cublasLtMatmul(
                handle, desc, &alpha,
                b_t_fp8.data_ptr(), aDesc,
                a_fp8.data_ptr(), bDesc,
                &beta,
                nullptr, cDesc,
                out_bf16.data_ptr(), dDesc,
                &heurs[best_idx].algo, aux.ws[0], g_lt_ws_bytes, stream);
            TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "FP8 batched cublasLtMatmul failed: ", (int)st);
            if (!have_algo) {
                std::lock_guard<std::mutex> lock(g_lt_mu);
                g_lt_algos[akey] = heurs[best_idx].algo;
            }
        }
        cublasLtMatrixLayoutDestroy(aDesc);
        cublasLtMatrixLayoutDestroy(bDesc);
        cublasLtMatrixLayoutDestroy(cDesc);
        cublasLtMatrixLayoutDestroy(dDesc);
        return;
    }

    const uint8_t* a_base = reinterpret_cast<const uint8_t*>(a_fp8.data_ptr());
    const uint8_t* b_base = reinterpret_cast<const uint8_t*>(b_t_fp8.data_ptr());
    __nv_bfloat16* o_base = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());
    const float* sa_p = scale_a.data_ptr<float>();
    const float* sb_p = scale_b.data_ptr<float>();
    int64_t sb_stride = scale_b.dim() > 1 ? scale_b.stride(0) : 1;
    TORCH_CHECK((sb_stride * (int64_t)sizeof(float)) % 16 == 0, "per-layer FP8 scale_b rows must be 16-byte aligned");
    for (int64_t l = 0; l < L; ++l) {
        run_cublaslt_fp8_scalar_ptr(
            handle, stream, dev, 0, aux.ws[0],
            a_base + l * M * K,
            b_base + l * N * K,
            sa_p, sb_p + l * sb_stride, nullptr, nullptr,
            o_base + l * M * N,
            M, N, K, false, false, false, fast_accum);
    }
}

__device__ __forceinline__ void unpack8_fp8_e4m3(uint2 v, float2 f[4]) {
    uint16_t u0 = (uint16_t)(v.x & 0xffffu);
    uint16_t u1 = (uint16_t)(v.x >> 16);
    uint16_t u2 = (uint16_t)(v.y & 0xffffu);
    uint16_t u3 = (uint16_t)(v.y >> 16);
    f[0] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u0));
    f[1] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u1));
    f[2] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u2));
    f[3] = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&u3));
}

// No-SMEM-row 1-warp-per-token (4 tokens/CTA) FP8 QK-norm + RoPE for head_dim == 96, num_heads == 8.
// Zero SMEM staging, zero __syncthreads(), direct 32-byte coalesced uint2 loads/stores across 4 lanes/head.
template <int KIND>
__global__ void qknorm_rope_d96_fp8_w1_kernel(
    uint8_t* __restrict__ buf_fp8,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int32_t tokens,
    int32_t streams) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t tok = blockIdx.x * 4 + warp;
    if (tok >= tokens) {
        SPECENC_PDL_TRIGGER();
        return;
    }

    int32_t h_in_row = lane >> 2;
    int32_t h_lane = lane & 3;
    const float4* cptr = reinterpret_cast<const float4*>(cos_tbl + (int64_t)tok * 48);
    const float4* sptr = reinterpret_cast<const float4*>(sin_tbl + (int64_t)tok * 48);
    float4 c0 = cptr[h_lane],     s0 = sptr[h_lane];
    float4 c1 = cptr[h_lane + 4], s1 = sptr[h_lane + 4];
    float4 c2 = cptr[h_lane + 8], s2 = sptr[h_lane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;

    constexpr int32_t SLOTS = (KIND == 0) ? 3 : ((KIND == 2) ? 2 : 1);
    constexpr int32_t ACTIVE_SLOTS = (KIND == 0) ? 2 : 1;
    int64_t tok_base_u2 = (int64_t)tok * streams * SLOTS * 96;
    int32_t row_stride_u2 = SLOTS * 96;

    for (int32_t s = 0; s < streams; ++s) {
        #pragma unroll
        for (int32_t slot = 0; slot < ACTIVE_SLOTS; ++slot) {
            uint2* hptr = reinterpret_cast<uint2*>(buf_fp8) + tok_base_u2 + (int64_t)s * row_stride_u2 + slot * 96 + h_in_row * 12;
            float2 f0[4], f1[4], f2[4];
            unpack8_fp8_e4m3(hptr[h_lane], f0);
            unpack8_fp8_e4m3(hptr[h_lane + 4], f1);
            unpack8_fp8_e4m3(hptr[h_lane + 8], f2);
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                     + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                     + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
            float inv = rsqrtf(fmaxf(sum, 1e-24f)) * 256.0f;
            float2 o0[4], o1[4], o2[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float e0 = f0[i].x * inv, od0 = f0[i].y * inv;
                o0[i] = make_float2(e0 * cf0[i] - od0 * sf0[i], e0 * sf0[i] + od0 * cf0[i]);
                float e1 = f1[i].x * inv, od1 = f1[i].y * inv;
                o1[i] = make_float2(e1 * cf1[i] - od1 * sf1[i], e1 * sf1[i] + od1 * cf1[i]);
                float e2 = f2[i].x * inv, od2 = f2[i].y * inv;
                o2[i] = make_float2(e2 * cf2[i] - od2 * sf2[i], e2 * sf2[i] + od2 * cf2[i]);
            }
            hptr[h_lane]     = pack8_fp8_e4m3(o0, 1.0f);
            hptr[h_lane + 4] = pack8_fp8_e4m3(o1, 1.0f);
            hptr[h_lane + 8] = pack8_fp8_e4m3(o2, 1.0f);
        }
    }
    SPECENC_PDL_TRIGGER();
}

// No-SMEM-row 4-warp-per-token variant for large stream counts (cross-K Sk=35).
template <int KIND>
__global__ void qknorm_rope_d96_fp8_w4_kernel(
    uint8_t* __restrict__ buf_fp8,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int32_t streams) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_cos[tid] = cos_tbl[(int64_t)tok * 48 + tid];
        smem_sin[tid] = sin_tbl[(int64_t)tok * 48 + tid];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t h_in_row = lane >> 2;
    int32_t h_lane = lane & 3;
    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[h_lane],     s0 = sptr[h_lane];
    float4 c1 = cptr[h_lane + 4], s1 = sptr[h_lane + 4];
    float4 c2 = cptr[h_lane + 8], s2 = sptr[h_lane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;

    constexpr int32_t SLOTS = (KIND == 0) ? 3 : ((KIND == 2) ? 2 : 1);
    int64_t tok_base_u2 = (int64_t)tok * streams * SLOTS * 96;
    int32_t row_stride_u2 = SLOTS * 96;

    for (int32_t s = warp; s < streams; s += 4) {
        uint2* hptr = reinterpret_cast<uint2*>(buf_fp8) + tok_base_u2 + (int64_t)s * row_stride_u2 + h_in_row * 12;
        float2 f0[4], f1[4], f2[4];
        unpack8_fp8_e4m3(hptr[h_lane], f0);
        unpack8_fp8_e4m3(hptr[h_lane + 4], f1);
        unpack8_fp8_e4m3(hptr[h_lane + 8], f2);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum += f0[i].x * f0[i].x + f0[i].y * f0[i].y
                 + f1[i].x * f1[i].x + f1[i].y * f1[i].y
                 + f2[i].x * f2[i].x + f2[i].y * f2[i].y;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
        float inv = rsqrtf(fmaxf(sum, 1e-24f)) * 256.0f;
        float2 o0[4], o1[4], o2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, od0 = f0[i].y * inv;
            o0[i] = make_float2(e0 * cf0[i] - od0 * sf0[i], e0 * sf0[i] + od0 * cf0[i]);
            float e1 = f1[i].x * inv, od1 = f1[i].y * inv;
            o1[i] = make_float2(e1 * cf1[i] - od1 * sf1[i], e1 * sf1[i] + od1 * cf1[i]);
            float e2 = f2[i].x * inv, od2 = f2[i].y * inv;
            o2[i] = make_float2(e2 * cf2[i] - od2 * sf2[i], e2 * sf2[i] + od2 * cf2[i]);
        }
        hptr[h_lane]     = pack8_fp8_e4m3(o0, 1.0f);
        hptr[h_lane + 4] = pack8_fp8_e4m3(o1, 1.0f);
        hptr[h_lane + 8] = pack8_fp8_e4m3(o2, 1.0f);
    }
    SPECENC_PDL_TRIGGER();
}

void qknorm_rope_inplace_fp8(
    torch::Tensor buf_fp8,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t streams,
    int64_t num_heads,
    int64_t head_dim,
    int64_t mode,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf_fp8.device());
    TORCH_CHECK(buf_fp8.is_contiguous() && head_dim == 96 && num_heads == 8);
    int32_t slots = (mode == 0) ? 3 : ((mode == 2) ? 2 : 1);
    int64_t rows = buf_fp8.numel() / ((int64_t)slots * num_heads * head_dim);
    if (rows == 0) return;
    TORCH_CHECK(rows % streams == 0);
    int32_t tokens = (int32_t)(rows / streams);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (mode == 0) {
        int blocks = (tokens + 3) / 4;
        launch_maybe_pdl(
            qknorm_rope_d96_fp8_w1_kernel<0>, dim3(blocks), dim3(128), stream, use_pdl,
            reinterpret_cast<uint8_t*>(buf_fp8.data_ptr()),
            cos.data_ptr<float>(), sin.data_ptr<float>(),
            tokens, (int32_t)streams);
    } else if (mode == 1) {
        int blocks = (tokens + 3) / 4;
        launch_maybe_pdl(
            qknorm_rope_d96_fp8_w1_kernel<1>, dim3(blocks), dim3(128), stream, use_pdl,
            reinterpret_cast<uint8_t*>(buf_fp8.data_ptr()),
            cos.data_ptr<float>(), sin.data_ptr<float>(),
            tokens, (int32_t)streams);
    } else {
        launch_maybe_pdl(
            qknorm_rope_d96_fp8_w4_kernel<2>, dim3(tokens), dim3(128), stream, use_pdl,
            reinterpret_cast<uint8_t*>(buf_fp8.data_ptr()),
            cos.data_ptr<float>(), sin.data_ptr<float>(),
            (int32_t)streams);
    }
}
"""


def pdl_enabled(device: torch.device) -> bool:
    if os.environ.get("SPECENC_ENABLE_PDL", "0") != "1":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 9


def get_fp8_ops():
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

            _MOD = load_inline(
                name="specenc_fp8_ops_clean3",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "expand_init_norm_d768_fp8_s",
                    "preshift_rmsnorm_d768_fp8_s",
                    "residual_rmsnorm_shift_d768_fp8_s",
                    "moe_combine_next_norm_d768_fp8_s",
                    "residual_rmsnorm_shift_router_d768_fp8_s",
                    "moe_gather_fp8",
                    "cublaslt_fp8_gemm_s",
                    "moe_cublaslt_ffn_fp8_s",
                    "dispatch_meta_e8_cuda",
                    "cublaslt_fp8_bmm_s",
                    "depth_readout_unit_rms_fp8_s",
                    "qknorm_rope_inplace_fp8",
                ],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                extra_ldflags=["-lcublasLt"],
                verbose=False,
            )
        except Exception as exc:
            import sys

            print(f"[specenc._cuda_ops_fp8] JIT compile failed: {exc}", file=sys.stderr, flush=True)
            _FAILED = True
            return None
    return _MOD
