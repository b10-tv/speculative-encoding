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

void inplace_gelu_bf16(torch::Tensor x, bool use_pdl);
void moe_gather_bf16(torch::Tensor z, torch::Tensor order, torch::Tensor out, int64_t top_k, bool use_pdl);
void moe_combine_add_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor residual,
    torch::Tensor out,
    bool has_residual,
    bool use_pdl);
void moe_combine_next_norm_d768_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor residual,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_next_shifted,
    double eps,
    int64_t streams,
    bool has_residual,
    bool use_pdl);
void qknorm_rope_inplace_bf16(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    int64_t head_dim,
    int64_t mode,
    bool use_pdl);
void depth_readout_unit_rms_bf16(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor out,
    double eps,
    bool has_readout,
    bool use_pdl);
void kv_epilogue_rope_store_bf16(
    torch::Tensor proj,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor k_norm,
    torch::Tensor bias_r,
    torch::Tensor bias_k,
    torch::Tensor bias_v,
    torch::Tensor perp_sq,
    torch::Tensor out,
    int64_t h_off,
    int64_t kv_heads,
    int64_t head_dim,
    int64_t r_dim,
    int64_t target_width,
    double eps_h,
    double eps_k,
    bool has_knorm,
    bool has_bias,
    bool use_pdl);
torch::Tensor cublaslt_gemm_gelu(torch::Tensor a, torch::Tensor b_t);
void cublaslt_gemm_gelu_out(torch::Tensor a, torch::Tensor b_t, torch::Tensor out);
void cublaslt_gemm_out(torch::Tensor a, torch::Tensor b_t, torch::Tensor out);
void moe_cublaslt_ffn_bf16(
    torch::Tensor z_sorted,
    torch::Tensor up_t,
    torch::Tensor down_t,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    int64_t nstreams);
void moe_dispatch_e8_cuda(
    torch::Tensor keys,
    torch::Tensor offs_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl);
void rope_inv_freq_full_cuda(
    torch::Tensor positions,
    torch::Tensor inv_freq,
    torch::Tensor cos_out,
    torch::Tensor sin_out,
    double attn_scaling,
    bool use_pdl);
void preshift_rmsnorm_d768_bf16_v2(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    int64_t streams,
    bool use_pdl);
void residual_rmsnorm_shift_router_d768_v2_bf16(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    int64_t streams,
    bool use_pdl);
void rmsnorm_bf16(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    bool use_pdl);
void expand_init_norm_d768_bf16(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor out_shifted,
    double eps,
    int64_t streams,
    bool use_pdl);
void rope_tables_cuda(
    torch::Tensor positions,
    torch::Tensor cos_out,
    torch::Tensor sin_out,
    int64_t half_dim,
    double theta,
    bool use_pdl);
void residual_rmsnorm_shift_d768_bf16(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor out_shifted,
    torch::Tensor out_content,
    double eps,
    int64_t streams,
    bool has_add,
    bool write_content,
    bool use_pdl);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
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

__global__ void inplace_gelu_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t n8) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n8) {
        uint4 v = reinterpret_cast<uint4*>(x)[idx];
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            f.x = fast_gelu(f.x);
            f.y = fast_gelu(f.y);
            p[i] = __float22bfloat162_rn(f);
        }
        reinterpret_cast<uint4*>(x)[idx] = v;
    }
    SPECENC_PDL_TRIGGER();
}

void inplace_gelu_bf16(torch::Tensor x, bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int64_t n = x.numel();
    TORCH_CHECK(n % 8 == 0 && x.is_contiguous() && x.scalar_type() == at::kBFloat16);
    if (n == 0) return;
    int64_t n8 = n / 8;
    int threads = 256;
    int blocks = (int)((n8 + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        inplace_gelu_bf16_kernel, dim3(blocks), dim3(threads), stream, use_pdl,
        reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), n8);
}

__global__ void moe_gather_d768_tk2_bf16_kernel(
    const __nv_bfloat16* __restrict__ z,
    const int32_t* __restrict__ order,
    __nv_bfloat16* __restrict__ out,
    int64_t total_rows) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int64_t pos = (int64_t)blockIdx.x * 8 + warp;
    if (pos < total_rows) {
        int64_t src_row = (int64_t)(order[pos] >> 1);
        const uint4* sp = reinterpret_cast<const uint4*>(z) + src_row * 96;
        uint4* dp = reinterpret_cast<uint4*>(out) + pos * 96;
        uint4 v0 = sp[lane], v1 = sp[lane + 32], v2 = sp[lane + 64];
        dp[lane] = v0;
        dp[lane + 32] = v1;
        dp[lane + 64] = v2;
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void moe_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ z,
    const int32_t* __restrict__ order,
    __nv_bfloat16* __restrict__ out,
    int64_t total_rows,
    int32_t width8,
    int32_t top_k) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_vec = total_rows * width8;
    if (idx < total_vec) {
        int64_t pos = idx / width8;
        int32_t col8 = (int32_t)(idx - pos * width8);
        int64_t src_row = (int64_t)(order[pos] / top_k);
        uint4 v = reinterpret_cast<const uint4*>(z)[src_row * width8 + col8];
        reinterpret_cast<uint4*>(out)[idx] = v;
    }
    SPECENC_PDL_TRIGGER();
}

void moe_gather_bf16(torch::Tensor z, torch::Tensor order, torch::Tensor out, int64_t top_k, bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(z.device());
    TORCH_CHECK(z.is_contiguous() && order.is_contiguous() && out.is_contiguous());
    TORCH_CHECK(z.scalar_type() == at::kBFloat16 && order.scalar_type() == at::kInt && out.scalar_type() == at::kBFloat16);
    int64_t width = z.size(1);
    TORCH_CHECK(width % 8 == 0);
    int64_t total_rows = order.numel();
    if (total_rows == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (width == 768 && top_k == 2) {
        int blocks = (int)((total_rows + 7) / 8);
        launch_maybe_pdl(
            moe_gather_d768_tk2_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
            reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()),
            order.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            total_rows);
        return;
    }
    int32_t width8 = (int32_t)(width / 8);
    int64_t total_vec = total_rows * width8;
    int threads = 256;
    int blocks = (int)((total_vec + threads - 1) / threads);
    launch_maybe_pdl(
        moe_gather_bf16_kernel, dim3(blocks), dim3(threads), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()),
        order.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        total_rows, width8, (int32_t)top_k);
}

template <bool HAS_RES>
__global__ void moe_combine_add_d768_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int64_t rows) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int64_t row = (int64_t)blockIdx.x * 8 + warp;
    if (row < rows) {
        int64_t p0 = (int64_t)inv_order[row * 2];
        int64_t p1 = (int64_t)inv_order[row * 2 + 1];
        float w0 = weights[row * 2];
        float w1 = weights[row * 2 + 1];
        const uint4* y0p = reinterpret_cast<const uint4*>(y_sorted) + p0 * 96;
        const uint4* y1p = reinterpret_cast<const uint4*>(y_sorted) + p1 * 96;
        const uint4* dp = reinterpret_cast<const uint4*>(dense) + row * 96;
        const uint4* rp = reinterpret_cast<const uint4*>(residual) + row * 96;
        uint4* op = reinterpret_cast<uint4*>(out) + row * 96;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int32_t c = lane + k * 32;
            uint4 v0 = y0p[c], v1 = y1p[c], vd = dp[c];
            uint4 vr;
            if constexpr (HAS_RES) vr = rp[c];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&vd);
            const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&vr);
            uint4 vo;
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vo);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                float2 fd = __bfloat1622float2(bd[i]);
                float2 acc = make_float2(fd.x + w0 * f0.x + w1 * f1.x, fd.y + w0 * f0.y + w1 * f1.y);
                if constexpr (HAS_RES) {
                    float2 fr = __bfloat1622float2(br[i]);
                    acc.x += fr.x;
                    acc.y += fr.y;
                }
                bo[i] = __float22bfloat162_rn(acc);
            }
            op[c] = vo;
        }
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void moe_combine_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int32_t width8,
    bool has_residual) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_vec = rows * width8;
    if (idx < total_vec) {
        int64_t row = idx / width8;
        int32_t col8 = (int32_t)(idx - row * width8);
        int64_t p0 = (int64_t)inv_order[row * 2];
        int64_t p1 = (int64_t)inv_order[row * 2 + 1];
        float w0 = weights[row * 2];
        float w1 = weights[row * 2 + 1];
        uint4 v0 = reinterpret_cast<const uint4*>(y_sorted)[p0 * width8 + col8];
        uint4 v1 = reinterpret_cast<const uint4*>(y_sorted)[p1 * width8 + col8];
        uint4 vd = reinterpret_cast<const uint4*>(dense)[idx];
        uint4 vr;
        if (has_residual) {
            vr = reinterpret_cast<const uint4*>(residual)[idx];
        }
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&vd);
        const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&vr);
        uint4 vout;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vout);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            float2 fd = __bfloat1622float2(bd[i]);
            float2 acc;
            acc.x = fd.x + w0 * f0.x + w1 * f1.x;
            acc.y = fd.y + w0 * f0.y + w1 * f1.y;
            if (has_residual) {
                float2 fr = __bfloat1622float2(br[i]);
                acc.x += fr.x;
                acc.y += fr.y;
            }
            bo[i] = __float22bfloat162_rn(acc);
        }
        reinterpret_cast<uint4*>(out)[idx] = vout;
    }
    SPECENC_PDL_TRIGGER();
}

void moe_combine_add_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor residual,
    torch::Tensor out,
    bool has_residual,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(dense.device());
    TORCH_CHECK(y_sorted.is_contiguous() && inv_order.is_contiguous() && weights.is_contiguous() && dense.is_contiguous() && out.is_contiguous());
    if (has_residual) {
        TORCH_CHECK(residual.is_contiguous());
    }
    int64_t rows = dense.size(0);
    int64_t width = dense.size(1);
    TORCH_CHECK(width % 8 == 0);
    if (rows == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (width == 768) {
        int blocks = (int)((rows + 7) / 8);
        if (has_residual) {
            launch_maybe_pdl(
                moe_combine_add_d768_bf16_kernel<true>, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
                inv_order.data_ptr<int32_t>(),
                weights.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                rows);
        } else {
            launch_maybe_pdl(
                moe_combine_add_d768_bf16_kernel<false>, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
                inv_order.data_ptr<int32_t>(),
                weights.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                rows);
        }
        return;
    }
    int32_t width8 = (int32_t)(width / 8);
    int64_t total_vec = rows * width8;
    int threads = 256;
    int blocks = (int)((total_vec + threads - 1) / threads);
    launch_maybe_pdl(
        moe_combine_add_bf16_kernel, dim3(blocks), dim3(threads), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
        inv_order.data_ptr<int32_t>(),
        weights.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(has_residual ? residual.data_ptr() : dense.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows, width8, has_residual);
}

// Fast templated uint4 kernel for head_dim == 96 (48 pairs = 12 uint4 per head, 4 threads/head).
template <int KIND>
__global__ void qknorm_rope_d96_inplace_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ scale_tbl,
    int32_t rows,
    int32_t streams,
    int32_t num_heads) {
    SPECENC_PDL_WAIT();
    int32_t lane = threadIdx.x & 3;
    int32_t head_in_blk = threadIdx.x >> 2;
    int32_t heads_per_row = (KIND == 0) ? (num_heads * 2) : num_heads;
    int32_t task_id = blockIdx.x * 64 + head_in_blk;
    if (task_id < rows * heads_per_row) {
        int32_t row = task_id / heads_per_row;
        int32_t rem = task_id - row * heads_per_row;
        int32_t slot = 0, h = rem;
        bool apply_scale = (KIND == 1);
        if constexpr (KIND == 0) {
            if (rem >= num_heads) {
                slot = 1;
                h = rem - num_heads;
            }
            apply_scale = (slot == 0);
        }
        int32_t tok = (streams == 8) ? (row >> 3) : (row / streams);
        constexpr int32_t SLOTS = (KIND == 0) ? 3 : ((KIND == 2) ? 2 : 1);
        int64_t base_u4 = ((int64_t)row * SLOTS + slot) * (num_heads * 12) + h * 12;
        uint4* hptr = reinterpret_cast<uint4*>(buf) + base_u4;
        const float4* cptr = reinterpret_cast<const float4*>(cos_tbl + (int64_t)tok * 48);
        const float4* sptr = reinterpret_cast<const float4*>(sin_tbl + (int64_t)tok * 48);

        uint4 v0 = hptr[lane];
        uint4 v1 = hptr[lane + 4];
        uint4 v2 = hptr[lane + 8];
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
        if (apply_scale) {
            inv *= expf(scale_tbl[h]);
        }
        float4 c0 = cptr[lane],     s0 = sptr[lane];
        float4 c1 = cptr[lane + 4], s1 = sptr[lane + 4];
        float4 c2 = cptr[lane + 8], s2 = sptr[lane + 8];
        const float* cf0 = &c0.x; const float* sf0 = &s0.x;
        const float* cf1 = &c1.x; const float* sf1 = &s1.x;
        const float* cf2 = &c2.x; const float* sf2 = &s2.x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, o0 = f0[i].y * inv;
            b0[i] = __float22bfloat162_rn(make_float2(e0 * cf0[i] - o0 * sf0[i], e0 * sf0[i] + o0 * cf0[i]));
            float e1 = f1[i].x * inv, o1 = f1[i].y * inv;
            b1[i] = __float22bfloat162_rn(make_float2(e1 * cf1[i] - o1 * sf1[i], e1 * sf1[i] + o1 * cf1[i]));
            float e2 = f2[i].x * inv, o2 = f2[i].y * inv;
            b2[i] = __float22bfloat162_rn(make_float2(e2 * cf2[i] - o2 * sf2[i], e2 * sf2[i] + o2 * cf2[i]));
        }
        hptr[lane] = v0;
        hptr[lane + 4] = v1;
        hptr[lane + 8] = v2;
    }
    SPECENC_PDL_TRIGGER();
}

// Generic fallback for head_dim != 96 (e.g. 64, 128).
__global__ void qknorm_rope_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const float* __restrict__ scale_tbl,
    int32_t rows,
    int32_t streams,
    int32_t num_heads,
    int32_t half_dim,
    int32_t row_stride_pairs,
    int32_t slot_stride_pairs,
    int32_t mode) {
    SPECENC_PDL_WAIT();
    int32_t lane = threadIdx.x & 15;
    int32_t task_in_block = threadIdx.x >> 4;
    int32_t heads_per_row = (mode == 0) ? (num_heads * 2) : num_heads;
    int32_t task_id = blockIdx.x * 16 + task_in_block;
    if (task_id < rows * heads_per_row) {
        int32_t row = task_id / heads_per_row;
        int32_t rem = task_id - row * heads_per_row;
        int32_t slot = 0, h = rem;
        bool apply_scale = (mode == 1);
        if (mode == 0) {
            slot = (rem >= num_heads) ? 1 : 0;
            h = (rem >= num_heads) ? (rem - num_heads) : rem;
            apply_scale = (slot == 0);
        }
        int32_t tok = row / streams;
        __nv_bfloat162* head_ptr = reinterpret_cast<__nv_bfloat162*>(buf)
            + (int64_t)row * row_stride_pairs + (int64_t)slot * slot_stride_pairs + (int64_t)h * half_dim;
        const float* c_ptr = cos_tbl + (int64_t)tok * half_dim;
        const float* s_ptr = sin_tbl + (int64_t)tok * half_dim;

        float sum_sq = 0.0f;
        for (int32_t p = lane; p < half_dim; p += 16) {
            float2 f = __bfloat1622float2(head_ptr[p]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset, 16);
        }
        float inv_norm = rsqrtf(fmaxf(sum_sq, 1e-24f));
        if (apply_scale) {
            inv_norm *= expf(scale_tbl[h]);
        }
        for (int32_t p = lane; p < half_dim; p += 16) {
            float2 f = __bfloat1622float2(head_ptr[p]);
            float e = f.x * inv_norm;
            float o = f.y * inv_norm;
            float c = c_ptr[p];
            float s = s_ptr[p];
            head_ptr[p] = __float22bfloat162_rn(make_float2(e * c - o * s, e * s + o * c));
        }
    }
    SPECENC_PDL_TRIGGER();
}

// Zero-division SMEM-cos kernel for self-attn Q and K (kind == 0, head_dim == 96, Sq == 8, H == 8):
// 1 CTA per token: loads cos/sin[tok, 0..47] once into SMEM, 64 head-workers process 128 heads (2 passes: Q then K).
// Zero-division SMEM-cos kernel for cross-attn Q (kind == 1, head_dim == 96, Sq == 8, H == 8):
// 1 CTA per token: 64 head-workers process all 8 streams x 8 heads in 1 pass!
// Optimized cross-attn K QK-norm + RoPE (kind == 2, head_dim == 96):
// 1 CTA per source token: 128 threads = 32 head-workers (4 threads/head) -> higher occupancy, 128-bit cos/sin SMEM loads.
__global__ void qknorm_rope_d96_cross_k_kernel(
    __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int32_t streams,
    int32_t num_heads) {
    SPECENC_PDL_WAIT();
    __shared__ float smem_cos[48];
    __shared__ float smem_sin[48];
    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 12) {
        reinterpret_cast<float4*>(smem_cos)[tid] = reinterpret_cast<const float4*>(cos_tbl + (int64_t)tok * 48)[tid];
        reinterpret_cast<float4*>(smem_sin)[tid] = reinterpret_cast<const float4*>(sin_tbl + (int64_t)tok * 48)[tid];
    }
    __syncthreads();

    int32_t lane = tid & 3;
    int32_t worker = tid >> 2;
    int32_t total_heads = streams * num_heads;
    const float4* cptr = reinterpret_cast<const float4*>(smem_cos);
    const float4* sptr = reinterpret_cast<const float4*>(smem_sin);
    float4 c0 = cptr[lane],     s0 = sptr[lane];
    float4 c1 = cptr[lane + 4], s1 = sptr[lane + 4];
    float4 c2 = cptr[lane + 8], s2 = sptr[lane + 8];
    const float* cf0 = &c0.x; const float* sf0 = &s0.x;
    const float* cf1 = &c1.x; const float* sf1 = &s1.x;
    const float* cf2 = &c2.x; const float* sf2 = &s2.x;

    int64_t tok_base_row = (int64_t)tok * streams;
    int32_t row_stride_u4 = 2 * num_heads * 12;

    for (int32_t idx = worker; idx < total_heads; idx += 32) {
        int32_t s = (num_heads == 8) ? (idx >> 3) : (idx / num_heads);
        int32_t h = (num_heads == 8) ? (idx & 7) : (idx - s * num_heads);
        int64_t base_u4 = (tok_base_row + s) * row_stride_u4 + h * 12;
        uint4* hptr = reinterpret_cast<uint4*>(buf) + base_u4;

        uint4 v0 = hptr[lane];
        uint4 v1 = hptr[lane + 4];
        uint4 v2 = hptr[lane + 8];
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
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e0 = f0[i].x * inv, o0 = f0[i].y * inv;
            b0[i] = __float22bfloat162_rn(make_float2(e0 * cf0[i] - o0 * sf0[i], e0 * sf0[i] + o0 * cf0[i]));
            float e1 = f1[i].x * inv, o1 = f1[i].y * inv;
            b1[i] = __float22bfloat162_rn(make_float2(e1 * cf1[i] - o1 * sf1[i], e1 * sf1[i] + o1 * cf1[i]));
            float e2 = f2[i].x * inv, o2 = f2[i].y * inv;
            b2[i] = __float22bfloat162_rn(make_float2(e2 * cf2[i] - o2 * sf2[i], e2 * sf2[i] + o2 * cf2[i]));
        }
        hptr[lane] = v0;
        hptr[lane + 4] = v1;
        hptr[lane + 8] = v2;
    }
    SPECENC_PDL_TRIGGER();
}

// Fast no-SMEM-row 128-bit uint4 QK-norm + RoPE for head_dim == 96, num_heads == 8.
// Each warp processes 1 full row (8 heads x 4 threads/head = 32 lanes); 4 consecutive uint4 loads per head = 64B = 2 full cache sectors.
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

    int32_t tok = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_cos[tid] = cos_tbl[(int64_t)tok * 48 + tid];
        smem_sin[tid] = sin_tbl[(int64_t)tok * 48 + tid];
    }
    if constexpr (MODE != 2) {
        if (tid < 8) smem_scale[tid] = expf(logit_scale[tid]);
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

    auto process_slot = [&](uint4* gptr, bool apply_scale) {
        uint4* hptr = gptr + h * 12;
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

void qknorm_rope_inplace_bf16(
    torch::Tensor buf,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor logit_scale,
    int64_t streams,
    int64_t num_heads,
    int64_t head_dim,
    int64_t mode,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(buf.device());
    TORCH_CHECK(buf.is_contiguous() && buf.scalar_type() == at::kBFloat16);
    TORCH_CHECK(head_dim % 2 == 0);
    int32_t slots = (mode == 0) ? 3 : ((mode == 2) ? 2 : 1);
    int64_t rows = buf.numel() / ((int64_t)slots * num_heads * head_dim);
    if (rows == 0) return;
    int64_t heads_per_row = (mode == 0) ? (num_heads * 2) : num_heads;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (head_dim == 96) {
        if (num_heads == 8 && (rows % streams == 0)) {
            int32_t tokens = (int32_t)(rows / streams);
            if (mode == 0) {
                launch_maybe_pdl(
                    qknorm_rope_d96_h8_coal_kernel<0, 4>, dim3(tokens), dim3(128), stream, use_pdl,
                    reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                    cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                    (int32_t)streams);
                return;
            } else if (mode == 1) {
                launch_maybe_pdl(
                    qknorm_rope_d96_h8_coal_kernel<1, 4>, dim3(tokens), dim3(128), stream, use_pdl,
                    reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                    cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                    (int32_t)streams);
                return;
            } else if (mode == 2) {
                launch_maybe_pdl(
                    qknorm_rope_d96_h8_coal_kernel<2, 4>, dim3(tokens), dim3(128), stream, use_pdl,
                    reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                    cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                    (int32_t)streams);
                return;
            }
        }
        if (mode == 2 && (rows % streams == 0)) {
            int32_t tokens = (int32_t)(rows / streams);
            launch_maybe_pdl(
                qknorm_rope_d96_cross_k_kernel, dim3(tokens), dim3(128), stream, use_pdl,
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                cos.data_ptr<float>(), sin.data_ptr<float>(),
                (int32_t)streams, (int32_t)num_heads);
            return;
        }
        int blocks = (int)((rows * heads_per_row + 63) / 64);
        if (mode == 0) {
            launch_maybe_pdl(
                qknorm_rope_d96_inplace_kernel<0>, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                (int32_t)rows, (int32_t)streams, (int32_t)num_heads);
        } else if (mode == 1) {
            launch_maybe_pdl(
                qknorm_rope_d96_inplace_kernel<1>, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                (int32_t)rows, (int32_t)streams, (int32_t)num_heads);
        } else {
            launch_maybe_pdl(
                qknorm_rope_d96_inplace_kernel<2>, dim3(blocks), dim3(256), stream, use_pdl,
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
                (int32_t)rows, (int32_t)streams, (int32_t)num_heads);
        }
        return;
    }
    int32_t half_dim = (int32_t)(head_dim / 2);
    int32_t slot_stride_pairs = (int32_t)(num_heads * half_dim);
    int32_t row_stride_pairs = slots * slot_stride_pairs;
    int blocks = (int)((rows * heads_per_row + 15) / 16);
    launch_maybe_pdl(
        qknorm_rope_inplace_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
        cos.data_ptr<float>(), sin.data_ptr<float>(), logit_scale.data_ptr<float>(),
        (int32_t)rows, (int32_t)streams, (int32_t)num_heads, half_dim,
        row_stride_pairs, slot_stride_pairs, (int32_t)mode);
}

// Fast shared-memory depth readout + unit RMSNorm for D == 768, S <= 16:
// 1 CTA per token t, loads states[t, 0..S-1, 0..767] once into SMEM, 8 warps compute all L layers!
template <int S_FIXED>
__global__ void depth_readout_rms_d768_fixed_kernel(
    const __nv_bfloat16* __restrict__ states,
    const float* __restrict__ readout,
    __nv_bfloat16* __restrict__ out,
    int32_t T,
    int32_t L,
    float eps) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_u4[S_FIXED * 96];
    int32_t t = blockIdx.x;
    int32_t tid = threadIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(states + (int64_t)t * S_FIXED * 768);
    #pragma unroll
    for (int i = tid; i < S_FIXED * 96; i += 256) {
        smem_u4[i] = src[i];
    }
    __syncthreads();

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    for (int32_t l = warp; l < L; l += 8) {
        const float* ro = readout + l * S_FIXED;
        float2 acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
        #pragma unroll
        for (int s = 0; s < S_FIXED; ++s) {
            float w = __ldg(ro + s);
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
                acc0[i].x = fmaf(w, f0.x, acc0[i].x); acc0[i].y = fmaf(w, f0.y, acc0[i].y);
                acc1[i].x = fmaf(w, f1.x, acc1[i].x); acc1[i].y = fmaf(w, f1.y, acc1[i].y);
                acc2[i].x = fmaf(w, f2.x, acc2[i].x); acc2[i].y = fmaf(w, f2.y, acc2[i].y);
            }
        }
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc0[i] = __bfloat1622float2(__float22bfloat162_rn(acc0[i]));
            acc1[i] = __bfloat1622float2(__float22bfloat162_rn(acc1[i]));
            acc2[i] = __bfloat1622float2(__float22bfloat162_rn(acc2[i]));
            sum_sq += acc0[i].x * acc0[i].x + acc0[i].y * acc0[i].y
                    + acc1[i].x * acc1[i].x + acc1[i].y * acc1[i].y
                    + acc2[i].x * acc2[i].x + acc2[i].y * acc2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        uint4 o0, o1, o2;
        __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bo0[i] = __float22bfloat162_rn(make_float2(acc0[i].x * scale, acc0[i].y * scale));
            bo1[i] = __float22bfloat162_rn(make_float2(acc1[i].x * scale, acc1[i].y * scale));
            bo2[i] = __float22bfloat162_rn(make_float2(acc2[i].x * scale, acc2[i].y * scale));
        }
        uint4* dst = reinterpret_cast<uint4*>(out + ((int64_t)l * T + t) * 768);
        dst[lane] = o0;
        dst[lane + 32] = o1;
        dst[lane + 64] = o2;
    }
    SPECENC_PDL_TRIGGER();
}

template <int S_MAX>
__global__ void depth_readout_rms_d768_kernel(
    const __nv_bfloat16* __restrict__ states,
    const float* __restrict__ readout,
    __nv_bfloat16* __restrict__ out,
    int32_t T,
    int32_t L,
    int32_t S,
    float eps) {
    SPECENC_PDL_WAIT();
    extern __shared__ uint4 smem_u4[];  // S * 96 uint4s (for S=8: 12 KB)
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
            // Round to bf16 before RMS to match UnifiedHead's einsum->norm boundary
            acc0[i] = __bfloat1622float2(__float22bfloat162_rn(acc0[i]));
            acc1[i] = __bfloat1622float2(__float22bfloat162_rn(acc1[i]));
            acc2[i] = __bfloat1622float2(__float22bfloat162_rn(acc2[i]));
            sum_sq += acc0[i].x * acc0[i].x + acc0[i].y * acc0[i].y
                    + acc1[i].x * acc1[i].x + acc1[i].y * acc1[i].y
                    + acc2[i].x * acc2[i].x + acc2[i].y * acc2[i].y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        uint4 o0, o1, o2;
        __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bo0[i] = __float22bfloat162_rn(make_float2(acc0[i].x * scale, acc0[i].y * scale));
            bo1[i] = __float22bfloat162_rn(make_float2(acc1[i].x * scale, acc1[i].y * scale));
            bo2[i] = __float22bfloat162_rn(make_float2(acc2[i].x * scale, acc2[i].y * scale));
        }
        uint4* dst = reinterpret_cast<uint4*>(out + ((int64_t)l * T + t) * 768);
        dst[lane] = o0;
        dst[lane + 32] = o1;
        dst[lane + 64] = o2;
    }
    SPECENC_PDL_TRIGGER();
}

void depth_readout_unit_rms_bf16(
    torch::Tensor states,
    torch::Tensor readout,
    torch::Tensor out,
    double eps,
    bool has_readout,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(states.device());
    int32_t T = (int32_t)states.size(0);
    int32_t S = (int32_t)states.size(1);
    int32_t D = (int32_t)states.size(2);
    int32_t L = (int32_t)out.size(0);
    TORCH_CHECK(has_readout && D == 768 && S <= 16 && states.is_contiguous() && out.is_contiguous());
    if (T == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (S == 8) {
        launch_maybe_pdl(
            depth_readout_rms_d768_fixed_kernel<8>, dim3(T), dim3(256), stream, use_pdl,
            reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
            readout.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            T, L, (float)eps);
        return;
    }
    size_t smem = (size_t)S * 96 * sizeof(uint4);
#if CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaFuncAttributes attr_fn{};
        if (cudaFuncGetAttributes(&attr_fn, (const void*)depth_readout_rms_d768_kernel<16>) == cudaSuccess && attr_fn.binaryVersion >= 90) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(T);
            cfg.blockDim = dim3(256);
            cfg.dynamicSmemBytes = smem;
            cfg.stream = stream;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            TORCH_CHECK(
                cudaLaunchKernelEx(
                    &cfg, depth_readout_rms_d768_kernel<16>,
                    reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
                    readout.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                    T, L, S, (float)eps) == cudaSuccess,
                "cudaLaunchKernelEx failed");
            return;
        }
    }
#endif
    depth_readout_rms_d768_kernel<16><<<T, 256, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
        readout.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        T, L, S, (float)eps);
}

// Vectorized 16-byte uint4 KV epilogue + K-norm + half-split RoPE + direct [L, 2, H+T, kv_heads, 128] store.
// 64 threads (2 warps) per (l, t): 8 threads per KV head (8 BF16 = 1 uint4 per half), 100% 128-bit coalesced!
// Fast 4-warp (1 warp per token, 4 tokens/CTA) KV epilogue + K-norm + RoPE + direct store for head_dim=128, r_dim=768.
// Eliminates SMEM reduction barriers (pure warp shuffle for ||r||^2) and broadcasts k_norm[l] via SMEM across 4 tokens.
template <bool HAS_KNORM, bool HAS_BIAS>
__global__ void kv_epilogue_rope_store_d128_w4_kernel(
    const __nv_bfloat16* __restrict__ proj,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const __nv_bfloat16* __restrict__ k_norm,
    const float* __restrict__ bias_r,
    const float* __restrict__ bias_k,
    const float* __restrict__ bias_v,
    const float* __restrict__ perp_sq,
    __nv_bfloat16* __restrict__ out,
    int32_t L,
    int32_t T,
    int32_t H_off,
    int64_t p_l,
    int64_t p_t,
    int64_t o_l,
    int64_t o_kv,
    int64_t o_t,
    int64_t o_h,
    int32_t kv_heads,
    int32_t r_dim,
    float inv_D,
    float eps_h,
    float eps_k) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_kn[16];
    int32_t l = blockIdx.y;
    int32_t tid = threadIdx.x;
    if constexpr (HAS_KNORM) {
        if (tid < 16) {
            smem_kn[tid] = reinterpret_cast<const uint4*>(k_norm + (int64_t)l * 128)[tid];
        }
        __syncthreads();
    }

    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t t = blockIdx.x * 4 + warp;
    if (t >= T) {
        SPECENC_PDL_TRIGGER();
        return;
    }

    int32_t kv_dim = kv_heads * 128;
    const __nv_bfloat16* p_base = proj + (int64_t)l * p_l + (int64_t)t * p_t;
    const uint4* r_u4 = reinterpret_cast<const uint4*>(p_base + 2 * kv_dim);
    float local_sq = 0.0f;
    if (r_dim == 768) {
        uint4 rv0 = r_u4[lane], rv1 = r_u4[lane + 32], rv2 = r_u4[lane + 64];
        const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
        const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
        const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&rv2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(rb0[i]);
            float2 f1 = __bfloat1622float2(rb1[i]);
            float2 f2 = __bfloat1622float2(rb2[i]);
            if constexpr (HAS_BIAS) {
                const float* br = bias_r + (int64_t)l * r_dim;
                int32_t c0 = lane * 8 + i * 2, c1 = c0 + 256, c2 = c0 + 512;
                f0.x += br[c0]; f0.y += br[c0 + 1];
                f1.x += br[c1]; f1.y += br[c1 + 1];
                f2.x += br[c2]; f2.y += br[c2 + 1];
            }
            local_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y;
        }
    } else {
        int32_t r_u4_n = r_dim >> 3;
        for (int32_t idx = lane; idx < r_u4_n; idx += 32) {
            uint4 rv = r_u4[idx];
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(rb[i]);
                if constexpr (HAS_BIAS) {
                    int32_t col = idx * 8 + i * 2;
                    const float* br = bias_r + (int64_t)l * r_dim;
                    f.x += br[col]; f.y += br[col + 1];
                }
                local_sq += f.x * f.x + f.y * f.y;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_xor_sync(0xffffffff, local_sq, off);
    }
    if constexpr (HAS_BIAS) local_sq += perp_sq[l];
    float inv_rms_h = rsqrtf(local_sq * inv_D + eps_h);

    int32_t g = lane & 7;
    int32_t h0 = lane >> 3;  // 0..3
    const float4* c0_p = reinterpret_cast<const float4*>(cos_tbl + (int64_t)t * 128 + g * 8);
    const float4* c1_p = reinterpret_cast<const float4*>(cos_tbl + (int64_t)t * 128 + 64 + g * 8);
    const float4* s0_p = reinterpret_cast<const float4*>(sin_tbl + (int64_t)t * 128 + g * 8);
    const float4* s1_p = reinterpret_cast<const float4*>(sin_tbl + (int64_t)t * 128 + 64 + g * 8);
    float4 c0a = c0_p[0], c0b = c0_p[1], c1a = c1_p[0], c1b = c1_p[1];
    float4 s0a = s0_p[0], s0b = s0_p[1], s1a = s1_p[0], s1b = s1_p[1];
    float c0[8] = {c0a.x, c0a.y, c0a.z, c0a.w, c0b.x, c0b.y, c0b.z, c0b.w};
    float c1[8] = {c1a.x, c1a.y, c1a.z, c1a.w, c1b.x, c1b.y, c1b.z, c1b.w};
    float s0[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
    float s1[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};

    float2 kn0[4], kn1[4];
    if constexpr (HAS_KNORM) {
        uint4 knu0 = smem_kn[g], knu1 = smem_kn[g + 8];
        const __nv_bfloat162* knb0 = reinterpret_cast<const __nv_bfloat162*>(&knu0);
        const __nv_bfloat162* knb1 = reinterpret_cast<const __nv_bfloat162*>(&knu1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kn0[i] = __bfloat1622float2(knb0[i]);
            kn1[i] = __bfloat1622float2(knb1[i]);
        }
    }

    __nv_bfloat16* out_t_base = out + (int64_t)l * o_l + (int64_t)(H_off + t) * o_t;
    unsigned mask8 = 0xFFu << (lane & 24);
    for (int32_t h = h0; h < kv_heads; h += 4) {
        int32_t h_off_el = h * 128;
        const uint4* k_u4 = reinterpret_cast<const uint4*>(p_base + h_off_el);
        const uint4* v_u4 = reinterpret_cast<const uint4*>(p_base + kv_dim + h_off_el);
        uint4 ku0 = k_u4[g], ku1 = k_u4[g + 8];
        uint4 vu0 = v_u4[g], vu1 = v_u4[g + 8];
        __nv_bfloat162* kb0 = reinterpret_cast<__nv_bfloat162*>(&ku0);
        __nv_bfloat162* kb1 = reinterpret_cast<__nv_bfloat162*>(&ku1);
        __nv_bfloat162* vb0 = reinterpret_cast<__nv_bfloat162*>(&vu0);
        __nv_bfloat162* vb1 = reinterpret_cast<__nv_bfloat162*>(&vu1);

        float2 kf0[4], kf1[4];
        float ksq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v0 = __bfloat1622float2(vb0[i]), v1 = __bfloat1622float2(vb1[i]);
            float2 k0 = __bfloat1622float2(kb0[i]), k1 = __bfloat1622float2(kb1[i]);
            if constexpr (HAS_BIAS) {
                int32_t col0 = h_off_el + g * 8 + i * 2;
                int32_t col1 = col0 + 64;
                k0.x += bias_k[(int64_t)l * kv_dim + col0]; k0.y += bias_k[(int64_t)l * kv_dim + col0 + 1];
                k1.x += bias_k[(int64_t)l * kv_dim + col1]; k1.y += bias_k[(int64_t)l * kv_dim + col1 + 1];
                v0.x += bias_v[(int64_t)l * kv_dim + col0]; v0.y += bias_v[(int64_t)l * kv_dim + col0 + 1];
                v1.x += bias_v[(int64_t)l * kv_dim + col1]; v1.y += bias_v[(int64_t)l * kv_dim + col1 + 1];
            }
            vb0[i] = __float22bfloat162_rn(make_float2(v0.x * inv_rms_h, v0.y * inv_rms_h));
            vb1[i] = __float22bfloat162_rn(make_float2(v1.x * inv_rms_h, v1.y * inv_rms_h));
            kf0[i] = __bfloat1622float2(__float22bfloat162_rn(make_float2(k0.x * inv_rms_h, k0.y * inv_rms_h)));
            kf1[i] = __bfloat1622float2(__float22bfloat162_rn(make_float2(k1.x * inv_rms_h, k1.y * inv_rms_h)));
            if constexpr (HAS_KNORM) {
                ksq += kf0[i].x * kf0[i].x + kf0[i].y * kf0[i].y + kf1[i].x * kf1[i].x + kf1[i].y * kf1[i].y;
            }
        }
        uint4* ov_u4 = reinterpret_cast<uint4*>(out_t_base + o_kv + (int64_t)h * o_h);
        ov_u4[g] = vu0;
        ov_u4[g + 8] = vu1;

        float kscale = 1.0f;
        if constexpr (HAS_KNORM) {
            ksq += __shfl_xor_sync(mask8, ksq, 4, 8);
            ksq += __shfl_xor_sync(mask8, ksq, 2, 8);
            ksq += __shfl_xor_sync(mask8, ksq, 1, 8);
            kscale = rsqrtf(ksq * (1.0f / 128.0f) + eps_k);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 k0 = kf0[i], k1 = kf1[i];
            if constexpr (HAS_KNORM) {
                k0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(k0.x * kscale, k0.y * kscale)));
                k1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(k1.x * kscale, k1.y * kscale)));
                k0.x *= kn0[i].x; k0.y *= kn0[i].y;
                k1.x *= kn1[i].x; k1.y *= kn1[i].y;
            }
            int j = 2 * i;
            kb0[i] = __float22bfloat162_rn(make_float2(k0.x * c0[j] - k1.x * s0[j], k0.y * c0[j + 1] - k1.y * s0[j + 1]));
            kb1[i] = __float22bfloat162_rn(make_float2(k1.x * c1[j] + k0.x * s1[j], k1.y * c1[j + 1] + k0.y * s1[j + 1]));
        }
        uint4* ok_u4 = reinterpret_cast<uint4*>(out_t_base + (int64_t)h * o_h);
        ok_u4[g] = ku0;
        ok_u4[g + 8] = ku1;
    }
    SPECENC_PDL_TRIGGER();
}

void kv_epilogue_rope_store_bf16(
    torch::Tensor proj,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor k_norm,
    torch::Tensor bias_r,
    torch::Tensor bias_k,
    torch::Tensor bias_v,
    torch::Tensor perp_sq,
    torch::Tensor out,
    int64_t h_off,
    int64_t kv_heads,
    int64_t head_dim,
    int64_t r_dim,
    int64_t target_width,
    double eps_h,
    double eps_k,
    bool has_knorm,
    bool has_bias,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(proj.device());
    TORCH_CHECK(head_dim == 128 && r_dim % 8 == 0 && proj.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
    int32_t L = (int32_t)proj.size(0);
    int32_t T = (int32_t)proj.size(1);
    if (T == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    float inv_D = 1.0f / (float)target_width;
    const __nv_bfloat16* p_ptr = reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr());
    const float* c_ptr = cos.data_ptr<float>();
    const float* s_ptr = sin.data_ptr<float>();
    const __nv_bfloat16* kn_ptr = has_knorm ? reinterpret_cast<const __nv_bfloat16*>(k_norm.data_ptr()) : p_ptr;
    const float* br_ptr = has_bias ? bias_r.data_ptr<float>() : c_ptr;
    const float* bk_ptr = has_bias ? bias_k.data_ptr<float>() : c_ptr;
    const float* bv_ptr = has_bias ? bias_v.data_ptr<float>() : c_ptr;
    const float* ps_ptr = has_bias ? perp_sq.data_ptr<float>() : c_ptr;
    __nv_bfloat16* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    dim3 grid((T + 3) / 4, L);
    dim3 block(128);
    auto launch4 = [&](auto fn) {
        launch_maybe_pdl(
            fn, grid, block, stream, use_pdl,
            p_ptr, c_ptr, s_ptr, kn_ptr, br_ptr, bk_ptr, bv_ptr, ps_ptr, o_ptr,
            L, T, (int32_t)h_off,
            proj.stride(0), proj.stride(1),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            (int32_t)kv_heads, (int32_t)r_dim, inv_D, (float)eps_h, (float)eps_k);
    };
    if (has_knorm && has_bias) launch4(kv_epilogue_rope_store_d128_w4_kernel<true, true>);
    else if (has_knorm && !has_bias) launch4(kv_epilogue_rope_store_d128_w4_kernel<true, false>);
    else if (!has_knorm && has_bias) launch4(kv_epilogue_rope_store_d128_w4_kernel<false, true>);
    else launch4(kv_epilogue_rope_store_d128_w4_kernel<false, false>);
}

struct AlgoKey {
    int device;
    int epilogue;
    int64_t N, K, M_bucket, align;
    bool operator==(const AlgoKey& o) const {
        return device == o.device && epilogue == o.epilogue && N == o.N && K == o.K && M_bucket == o.M_bucket && align == o.align;
    }
};

struct AlgoHash {
    size_t operator()(const AlgoKey& k) const {
        size_t h = (size_t)k.device * 31u + (size_t)k.epilogue;
        h = h * 1315423911u ^ (size_t)k.N;
        h = h * 1315423911u ^ (size_t)k.K;
        h = h * 1315423911u ^ (size_t)k.M_bucket;
        h = h * 1315423911u ^ (size_t)k.align;
        return h;
    }
};

struct PlanKey {
    int device;
    int epilogue;
    int64_t M, N, K;
    bool operator==(const PlanKey& o) const {
        return device == o.device && epilogue == o.epilogue && M == o.M && N == o.N && K == o.K;
    }
};

struct PlanHash {
    size_t operator()(const PlanKey& k) const {
        size_t h = (size_t)k.device * 31u + (size_t)k.epilogue;
        h = h * 1315423911u ^ (size_t)k.M;
        h = h * 1315423911u ^ (size_t)k.N;
        h = h * 1315423911u ^ (size_t)k.K;
        return h;
    }
};

struct LtPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr;
    cublasLtMatrixLayout_t bDesc = nullptr;
    cublasLtMatrixLayout_t cDesc = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct LtPlanCache {
    std::unordered_map<PlanKey, LtPlan, PlanHash> map;
    ~LtPlanCache() {
        for (auto& kv : map) {
            if (kv.second.aDesc) cublasLtMatrixLayoutDestroy(kv.second.aDesc);
            if (kv.second.bDesc) cublasLtMatrixLayoutDestroy(kv.second.bDesc);
            if (kv.second.cDesc) cublasLtMatrixLayoutDestroy(kv.second.cDesc);
        }
    }
    void clear() {
        for (auto& kv : map) {
            if (kv.second.aDesc) cublasLtMatrixLayoutDestroy(kv.second.aDesc);
            if (kv.second.bDesc) cublasLtMatrixLayoutDestroy(kv.second.bDesc);
            if (kv.second.cDesc) cublasLtMatrixLayoutDestroy(kv.second.cDesc);
        }
        map.clear();
    }
};

struct AuxStreams {
    cudaStream_t streams[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_done[4] = {nullptr, nullptr, nullptr, nullptr};
    void* ws[4] = {nullptr, nullptr, nullptr, nullptr};
    void* h_buf = nullptr;
    size_t h_buf_bytes = 0;
    int32_t* dispatch_block_counts = nullptr;
    size_t dispatch_block_cap = 0;
};
static std::mutex g_lt_mu;
static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoHash> g_lt_algos;
static std::unordered_map<int, cublasLtMatmulDesc_t> g_lt_desc_gelu;
static std::unordered_map<int, cublasLtMatmulDesc_t> g_lt_desc_none;
static thread_local std::unordered_map<int, AuxStreams> tl_lt_aux;
static thread_local LtPlanCache tl_lt_plans;
static constexpr size_t g_lt_ws_bytes = 32 * 1024 * 1024;
static constexpr size_t kMaxTlPlans = 64;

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
    auto res = tl_lt_aux.emplace(dev, std::move(a));
    return res.first->second;
}

static cublasLtMatmulDesc_t get_lt_desc(int dev, bool gelu) {
    std::lock_guard<std::mutex> lock(g_lt_mu);
    auto& dmap = gelu ? g_lt_desc_gelu : g_lt_desc_none;
    auto dit = dmap.find(dev);
    if (dit != dmap.end()) return dit->second;
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (gelu) {
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    }
    dmap[dev] = desc;
    return desc;
}

static inline int64_t bucket_m(int64_t m) {
    if (m <= 256) return 256;
    int64_t p = 256;
    while ((p << 1) <= m && p < (1LL << 20)) p <<= 1;
    int64_t step = p >> 2;
    return ((m + step - 1) / step) * step;
}

static inline int64_t m_align_bucket(int64_t m) {
    if ((m & 7) == 0) return 8;
    if ((m & 3) == 0) return 4;
    if ((m & 1) == 0) return 2;
    return 1;
}

static cublasLtMatmulAlgo_t select_best_lt_algo(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    void* ws,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t aDesc,
    cublasLtMatrixLayout_t bDesc,
    cublasLtMatrixLayout_t cDesc,
    const void* b_t_ptr,
    const void* a_ptr,
    const void* c_ptr,
    void* out_ptr,
    float alpha,
    float beta,
    int max_algos) {
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws_sz = g_lt_ws_bytes;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
    constexpr int kMaxHeur = 16;
    cublasLtMatmulHeuristicResult_t heurs[kMaxHeur];
    int req = std::min(max_algos, kMaxHeur);
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(handle, desc, aDesc, bDesc, cDesc, cDesc, pref, req, heurs, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    TORCH_CHECK(returned > 0, "cublasLtMatmulAlgoGetHeuristic returned 0 algorithms");

    int best_idx = 0;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_st);
    if (returned > 1 && cap_st == cudaStreamCaptureStatusNone && (beta == 0.0f || c_ptr != out_ptr)) {
        float best_ms = 1e30f;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int i = 0; i < returned; ++i) {
            cublasStatus_t tst = cublasLtMatmul(
                handle, desc, &alpha,
                b_t_ptr, aDesc,
                a_ptr, bDesc,
                &beta,
                c_ptr, cDesc,
                out_ptr, cDesc,
                &heurs[i].algo, ws, g_lt_ws_bytes, stream);
            if (tst != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(e0, stream);
            for (int r = 0; r < 3; ++r) {
                cublasLtMatmul(
                    handle, desc, &alpha,
                    b_t_ptr, aDesc,
                    a_ptr, bDesc,
                    &beta,
                    c_ptr, cDesc,
                    out_ptr, cDesc,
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
    return heurs[best_idx].algo;
}

static void run_cublaslt_gemm_ptr(
    cublasLtHandle_t handle,
    cudaStream_t stream,
    int dev,
    void* ws,
    const void* a_ptr,
    const void* b_t_ptr,
    void* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    bool gelu,
    bool cache_plan = false,
    const void* c_in_ptr = nullptr,
    float beta_val = 0.0f) {
    float alpha = 1.0f, beta = beta_val;
    const void* c_ptr = (c_in_ptr != nullptr) ? c_in_ptr : out_ptr;
    int epi_tag = (gelu ? 1 : 0) + (beta_val != 0.0f ? 2 : 0);
    if (cache_plan) {
        PlanKey pkey{dev, epi_tag, M, N, K};
        auto pit = tl_lt_plans.map.find(pkey);
        if (pit != tl_lt_plans.map.end()) {
            const LtPlan& plan = pit->second;
            cublasStatus_t st = cublasLtMatmul(
                handle, plan.desc, &alpha,
                b_t_ptr, plan.aDesc,
                a_ptr, plan.bDesc,
                &beta,
                c_ptr, plan.cDesc,
                out_ptr, plan.cDesc,
                &plan.algo, ws, g_lt_ws_bytes, stream);
            TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed");
            return;
        }
        if (tl_lt_plans.map.size() >= kMaxTlPlans) {
            tl_lt_plans.clear();
        }
        LtPlan plan{};
        plan.desc = get_lt_desc(dev, gelu);
        cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.cDesc, CUDA_R_16BF, N, M, N);
        plan.algo = select_best_lt_algo(
            handle, stream, ws, plan.desc, plan.aDesc, plan.bDesc, plan.cDesc,
            b_t_ptr, a_ptr, c_ptr, out_ptr, alpha, beta, 16);
        cublasStatus_t st = cublasLtMatmul(
            handle, plan.desc, &alpha,
            b_t_ptr, plan.aDesc,
            a_ptr, plan.bDesc,
            &beta,
            c_ptr, plan.cDesc,
            out_ptr, plan.cDesc,
            &plan.algo, ws, g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed");
        tl_lt_plans.map.emplace(pkey, plan);
        return;
    }

    cublasLtMatmulDesc_t desc;
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    int64_t mb = bucket_m(M);
    AlgoKey akey{dev, epi_tag, N, K, mb, m_align_bucket(M)};
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        auto& dmap = gelu ? g_lt_desc_gelu : g_lt_desc_none;
        auto dit = dmap.find(dev);
        if (dit == dmap.end()) {
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            if (gelu) {
                cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU;
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            }
            dmap[dev] = desc;
        } else {
            desc = dit->second;
        }
        auto ait = g_lt_algos.find(akey);
        if (ait != g_lt_algos.end()) {
            algo = ait->second;
            have_algo = true;
        }
    }

    cublasLtMatrixLayout_t aDesc, bDesc, cDesc;
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N, M, N);

    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (have_algo) {
        st = cublasLtMatmul(
            handle, desc, &alpha,
            b_t_ptr, aDesc,
            a_ptr, bDesc,
            &beta,
            c_ptr, cDesc,
            out_ptr, cDesc,
            &algo, ws, g_lt_ws_bytes, stream);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulAlgo_t best = select_best_lt_algo(
            handle, stream, ws, desc, aDesc, bDesc, cDesc,
            b_t_ptr, a_ptr, c_ptr, out_ptr, alpha, beta, 16);
        st = cublasLtMatmul(
            handle, desc, &alpha,
            b_t_ptr, aDesc,
            a_ptr, bDesc,
            &beta,
            c_ptr, cDesc,
            out_ptr, cDesc,
            &best, ws, g_lt_ws_bytes, stream);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed");
        if (!have_algo) {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            g_lt_algos[akey] = best;
        }
    }
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
}

void moe_cublaslt_ffn_bf16(
    torch::Tensor z_sorted,
    torch::Tensor up_t,
    torch::Tensor down_t,
    torch::Tensor y_sorted,
    std::vector<int64_t> ends,
    int64_t nstreams) {
    c10::cuda::CUDAGuard device_guard(z_sorted.device());
    TORCH_CHECK(z_sorted.is_contiguous() && up_t.is_contiguous() && down_t.is_contiguous() && y_sorted.is_contiguous());
    int64_t E = up_t.size(0);
    int64_t ffn = up_t.size(1);
    int64_t d = up_t.size(2);
    TORCH_CHECK((int64_t)ends.size() == E);
    int64_t max_m = 0, prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > max_m) max_m = cnt;
        prev = ends[e];
    }
    if (max_m == 0) return;

    int ns = (int)std::min<int64_t>(std::max<int64_t>(nstreams, 1), 4);
    int dev = z_sorted.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto main_s = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    size_t need_bytes = (size_t)ns * (size_t)max_m * (size_t)ffn * sizeof(__nv_bfloat16);
    if (aux.h_buf_bytes < need_bytes) {
        if (aux.h_buf != nullptr) {
            cudaStreamSynchronize(main_s);
            for (int i = 1; i < 4; ++i) {
                if (aux.streams[i] != nullptr) cudaStreamSynchronize(aux.streams[i]);
            }
            cudaFree(aux.h_buf);
            aux.h_buf = nullptr;
            aux.h_buf_bytes = 0;
        }
        TORCH_CHECK(cudaMalloc(&aux.h_buf, need_bytes) == cudaSuccess, "cudaMalloc h_buf failed");
        aux.h_buf_bytes = need_bytes;
    }
    const __nv_bfloat16* z_base = reinterpret_cast<const __nv_bfloat16*>(z_sorted.data_ptr());
    const __nv_bfloat16* up_base = reinterpret_cast<const __nv_bfloat16*>(up_t.data_ptr());
    const __nv_bfloat16* dn_base = reinterpret_cast<const __nv_bfloat16*>(down_t.data_ptr());
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_sorted.data_ptr());
    __nv_bfloat16* h_base = reinterpret_cast<__nv_bfloat16*>(aux.h_buf);

    if (ns > 1) {
        cudaEventRecord(aux.ev_start, main_s);
        for (int i = 1; i < ns; ++i) {
            cudaStreamWaitEvent(aux.streams[i], aux.ev_start, 0);
        }
    }
    prev = 0;
    for (int64_t e = 0; e < E; ++e) {
        int64_t cnt = ends[e] - prev;
        if (cnt > 0) {
            int si = (int)(e % ns);
            cudaStream_t st = (si == 0) ? (cudaStream_t)main_s : aux.streams[si];
            void* hp = h_base + (int64_t)si * max_m * ffn;
            run_cublaslt_gemm_ptr(
                handle, st, dev, aux.ws[si],
                z_base + prev * d,
                up_base + e * ffn * d,
                hp,
                cnt, ffn, d, true);
            run_cublaslt_gemm_ptr(
                handle, st, dev, aux.ws[si],
                hp,
                dn_base + e * d * ffn,
                y_base + prev * d,
                cnt, d, ffn, false);
        }
        prev = ends[e];
    }
    if (ns > 1) {
        for (int i = 1; i < ns; ++i) {
            cudaEventRecord(aux.ev_done[i], aux.streams[i]);
            cudaStreamWaitEvent(main_s, aux.ev_done[i], 0);
        }
    }
}

// Run dense FFN (on aux stream 1) concurrently with per-expert MoE FFN (on main_s / aux streams 2..ns)
// using cached cuBLASLt plans for dense and bucketed algos for experts!
// General vectorized uint4 RMSNorm for any width divisible by 8 (e.g. target embed_norm width=4096/5120/3840).
// 1 CTA (256 threads = 8 warps) per row.
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t width8,
    float inv_width,
    float eps) {
    SPECENC_PDL_WAIT();
    __shared__ float smem[8];
    int32_t row = blockIdx.x;
    int32_t tid = threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    const uint4* xp = reinterpret_cast<const uint4*>(x) + (int64_t)row * width8;
    const uint4* wp = reinterpret_cast<const uint4*>(weight);
    uint4* op = reinterpret_cast<uint4*>(out) + (int64_t)row * width8;

    float local_sq = 0.0f;
    for (int32_t i = tid; i < width8; i += 256) {
        uint4 v = xp[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(bp[j]);
            local_sq += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_xor_sync(0xffffffff, local_sq, off);
    }
    if (lane == 0) smem[warp] = local_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        smem[0] = rsqrtf(tot * inv_width + eps);
    }
    __syncthreads();
    float scale = smem[0];

    for (int32_t i = tid; i < width8; i += 256) {
        uint4 xv = xp[i];
        uint4 wv = wp[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            __nv_bfloat162 xn = __float22bfloat162_rn(make_float2(xf.x * scale, xf.y * scale));
            float2 xnf = __bfloat1622float2(xn);
            ob[j] = __float22bfloat162_rn(make_float2(xnf.x * wf.x, xnf.y * wf.y));
        }
        op[i] = ov;
    }
    SPECENC_PDL_TRIGGER();
}

void rmsnorm_bf16(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int64_t width = x.size(-1);
    TORCH_CHECK(width % 8 == 0 && x.is_contiguous() && weight.is_contiguous() && out.is_contiguous());
    int32_t rows = (int32_t)(x.numel() / width);
    if (rows == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        rmsnorm_bf16_kernel, dim3(rows), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        (int32_t)(width / 8), 1.0f / (float)width, (float)eps);
}

// Fuses start.expand(T, Sq, 768) + x init + Block 0 norm_self(x) + self_shift[s]:
// 1 warp per token t (8 warps/CTA -> 8 tokens/CTA), normalizes start_tok[t] ONCE and writes all Sq streams!
__global__ void expand_init_norm_d768_bf16_kernel(
    const __nv_bfloat16* __restrict__ start_tok,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out_x,
    __nv_bfloat16* __restrict__ out_shifted,
    int32_t tokens,
    int32_t streams,
    float eps) {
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
            uint4 ov0, ov1, ov2;
            __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
            __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 sh0 = __bfloat1622float2(sb0[i]);
                float2 sh1 = __bfloat1622float2(sb1[i]);
                float2 sh2 = __bfloat1622float2(sb2[i]);
                ob0[i] = __float22bfloat162_rn(make_float2(n0[i].x + sh0.x, n0[i].y + sh0.y));
                ob1[i] = __float22bfloat162_rn(make_float2(n1[i].x + sh1.x, n1[i].y + sh1.y));
                ob2[i] = __float22bfloat162_rn(make_float2(n2[i].x + sh2.x, n2[i].y + sh2.y));
            }
            uint4* osp = reinterpret_cast<uint4*>(out_shifted + row * 768);
            osp[lane] = ov0;
            osp[lane + 32] = ov1;
            osp[lane + 64] = ov2;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void expand_init_norm_d768_bf16(
    torch::Tensor start_tok,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor out_x,
    torch::Tensor out_shifted,
    double eps,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(start_tok.device());
    int32_t tokens = (int32_t)(start_tok.numel() / 768);
    if (tokens == 0) return;
    int blocks = (tokens + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        expand_init_norm_d768_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(start_tok.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_shifted.data_ptr()),
        tokens, (int32_t)streams, (float)eps);
}

__global__ void rope_tables_cuda_kernel(
    const int64_t* __restrict__ positions,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int32_t tokens,
    int32_t half_dim,
    double neg_log_theta_over_half) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)tokens * half_dim;
    if (idx < total) {
        int32_t t = (int32_t)(idx / half_dim);
        int32_t j = (int32_t)(idx - (int64_t)t * half_dim);
        double freq = exp((double)j * neg_log_theta_over_half);
        double angle = (double)positions[t] * freq;
        double s, c;
        sincos(angle, &s, &c);
        cos_out[idx] = (float)c;
        sin_out[idx] = (float)s;
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void rope_tables_d48_fast_kernel(
    const int64_t* __restrict__ positions,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int32_t tokens,
    double neg_log_theta_over_half) {
    SPECENC_PDL_WAIT();
    __shared__ double smem_freq[48];
    int32_t tid = threadIdx.x;
    if (tid < 48) {
        smem_freq[tid] = exp((double)tid * neg_log_theta_over_half);
    }
    __syncthreads();
    int32_t j = tid % 48;
    int32_t local_t = tid / 48;
    int32_t t = blockIdx.x * 4 + local_t;
    if (local_t < 4 && t < tokens) {
        double angle = (double)positions[t] * smem_freq[j];
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        angle -= nearbyint(angle * kInvTwoPi) * kTwoPi;
        float s, c;
        __sincosf((float)angle, &s, &c);
        int64_t out_idx = (int64_t)t * 48 + j;
        cos_out[out_idx] = c;
        sin_out[out_idx] = s;
    }
    SPECENC_PDL_TRIGGER();
}

void rope_tables_cuda(
    torch::Tensor positions,
    torch::Tensor cos_out,
    torch::Tensor sin_out,
    int64_t half_dim,
    double theta,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(positions.device());
    int32_t tokens = (int32_t)positions.numel();
    if (tokens == 0) return;
    double neg_log = -std::log(theta) / (double)half_dim;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (half_dim == 48) {
        int blocks = (tokens + 3) / 4;
        launch_maybe_pdl(
            rope_tables_d48_fast_kernel, dim3(blocks), dim3(192), stream, use_pdl,
            positions.data_ptr<int64_t>(),
            cos_out.data_ptr<float>(),
            sin_out.data_ptr<float>(),
            tokens, neg_log);
        return;
    }
    int64_t total = (int64_t)tokens * half_dim;
    int blocks = (int)((total + 255) / 256);
    launch_maybe_pdl(
        rope_tables_cuda_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        positions.data_ptr<int64_t>(),
        cos_out.data_ptr<float>(),
        sin_out.data_ptr<float>(),
        tokens, (int32_t)half_dim, neg_log);
}

// Single-kernel full-width [T, 2*half_dim] RoPE table from rotary_emb.inv_freq * positions * attention_scaling.
// Reduces angle in double precision mod 2*pi, then uses hardware __sincosf (fast SFU, accurate even at 1M context!).
__global__ void rope_inv_freq_full_kernel(
    const int64_t* __restrict__ positions,
    const float* __restrict__ inv_freq,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int32_t tokens,
    int32_t half_dim,
    float attn_scaling) {
    SPECENC_PDL_WAIT();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)tokens * half_dim;
    if (idx < total) {
        int32_t t = (int32_t)(idx / half_dim);
        int32_t j = (int32_t)(idx - (int64_t)t * half_dim);
        double angle = (double)positions[t] * (double)inv_freq[j];
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        angle -= nearbyint(angle * kInvTwoPi) * kTwoPi;
        float s, c;
        __sincosf((float)angle, &s, &c);
        float cf = c * attn_scaling;
        float sf = s * attn_scaling;
        int64_t row_base = (int64_t)t * (2 * half_dim);
        cos_out[row_base + j] = cf;
        cos_out[row_base + half_dim + j] = cf;
        sin_out[row_base + j] = sf;
        sin_out[row_base + half_dim + j] = sf;
    }
    SPECENC_PDL_TRIGGER();
}

void rope_inv_freq_full_cuda(
    torch::Tensor positions,
    torch::Tensor inv_freq,
    torch::Tensor cos_out,
    torch::Tensor sin_out,
    double attn_scaling,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(positions.device());
    int32_t tokens = (int32_t)positions.numel();
    int32_t half_dim = (int32_t)inv_freq.numel();
    if (tokens == 0 || half_dim == 0) return;
    int64_t total = (int64_t)tokens * half_dim;
    int blocks = (int)((total + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        rope_inv_freq_full_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        positions.data_ptr<int64_t>(),
        inv_freq.data_ptr<float>(),
        cos_out.data_ptr<float>(),
        sin_out.data_ptr<float>(),
        tokens, half_dim, (float)attn_scaling);
}

// Fast 3-kernel CUDA C++ E=8 stable expert dispatch:
// Pass 1: 1 CTA / 1024 keys -> per-block histogram [blocks, 8] in warp-reduced SMEM.
// Pass 2: 1 CTA (8 warps, 1 warp per expert) -> exclusive prefix sum across blocks + global expert offsets.
// Pass 3: 1 CTA / 1024 keys -> stable rank via warp ballot (__ballot_sync + __popc) -> scatter order & inv_order!
static constexpr int32_t kDispBlock = 1024;

__global__ void moe_disp_hist_e8_kernel(
    const int32_t* __restrict__ keys,
    int32_t* __restrict__ blk_counts,
    int32_t N,
    int32_t num_blocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t smem_cnt[8][32];  // [expert][warp] (256 threads = 8 warps, 4 items/thread)
    int32_t tid = threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    int32_t base = blockIdx.x * kDispBlock;
    int32_t c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int32_t idx = base + it * 256 + tid;
        if (idx < N) {
            int32_t k = keys[idx];
            if ((uint32_t)k < 8u) c[k]++;
        }
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int32_t v = c[e];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffff, v, off);
        }
        if (lane == 0) smem_cnt[e][warp] = v;
    }
    __syncthreads();
    if (tid < 8) {
        int32_t tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem_cnt[tid][w];
        blk_counts[(int64_t)tid * num_blocks + blockIdx.x] = tot;
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void moe_disp_scan_e8_kernel(
    int32_t* __restrict__ blk_counts,
    int32_t* __restrict__ offs_out,
    int32_t num_blocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t smem_tot[8];
    int32_t warp = threadIdx.x >> 5;  // 0..7 -> expert e
    int32_t lane = threadIdx.x & 31;
    int32_t* row = blk_counts + (int64_t)warp * num_blocks;
    int32_t running = 0;
    for (int32_t b = 0; b < num_blocks; b += 32) {
        int32_t idx = b + lane;
        int32_t val = (idx < num_blocks) ? row[idx] : 0;
        int32_t inc = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t up = __shfl_up_sync(0xffffffff, inc, off);
            if (lane >= off) inc += up;
        }
        if (idx < num_blocks) {
            row[idx] = running + (inc - val);
        }
        int32_t chunk_sum = __shfl_sync(0xffffffff, inc, 31);
        running += chunk_sum;
    }
    if (lane == 0) smem_tot[warp] = running;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        int32_t val = smem_tot[lane];
        int32_t inc = val;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t up = __shfl_up_sync(0xffu, inc, off);
            if (lane >= off) inc += up;
        }
        offs_out[lane] = inc;
        smem_tot[lane] = inc - val;  // exclusive global start for expert lane
    }
    __syncthreads();
    int32_t global_start = smem_tot[warp];
    for (int32_t idx = lane; idx < num_blocks; idx += 32) {
        row[idx] += global_start;
    }
    SPECENC_PDL_TRIGGER();
}

__global__ void moe_disp_scatter_e8_kernel(
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ blk_starts,
    int32_t* __restrict__ order_out,
    int32_t* __restrict__ inv_order_out,
    int32_t N,
    int32_t num_blocks) {
    SPECENC_PDL_WAIT();
    __shared__ int32_t smem_base[8];
    __shared__ int32_t smem_warp_cnt[8][8];  // [expert][warp]
    int32_t tid = threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;
    if (tid < 8) {
        smem_base[tid] = blk_starts[(int64_t)tid * num_blocks + blockIdx.x];
    }
    __syncthreads();

    uint32_t lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    int32_t base = blockIdx.x * kDispBlock;
    // Process 4 chunks of 256 items sequentially in order so stability is 100% preserved!
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int32_t idx = base + it * 256 + tid;
        int32_t k = (idx < N) ? keys[idx] : -1;
        int32_t lane_rank = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            uint32_t m = __ballot_sync(0xffffffff, k == e);
            if (k == e) lane_rank = __popc(m & lower_mask);
            if (lane == 0) smem_warp_cnt[e][warp] = __popc(m);
        }
        __syncthreads();
        if (k >= 0 && k < 8) {
            int32_t pref = smem_base[k];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) pref += smem_warp_cnt[k][w];
            }
            int32_t dest = pref + lane_rank;
            order_out[dest] = idx;
            inv_order_out[idx] = dest;
        }
        __syncthreads();
        if (tid < 8) {
            int32_t tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += smem_warp_cnt[tid][w];
            smem_base[tid] += tot;
        }
        __syncthreads();
    }
    SPECENC_PDL_TRIGGER();
}

void moe_dispatch_e8_cuda(
    torch::Tensor keys,
    torch::Tensor offs_out,
    torch::Tensor order_out,
    torch::Tensor inv_order_out,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(keys.device());
    TORCH_CHECK(keys.is_contiguous() && keys.scalar_type() == at::kInt);
    int32_t N = (int32_t)keys.numel();
    if (N == 0) {
        offs_out.zero_();
        return;
    }
    int32_t num_blocks = (N + kDispBlock - 1) / kDispBlock;
    int dev = keys.device().index();
    AuxStreams& aux = get_tl_aux(dev);
    size_t need = (size_t)8 * (size_t)num_blocks;
    if (aux.dispatch_block_cap < need) {
        if (aux.dispatch_block_counts != nullptr) {
            cudaStreamSynchronize(at::cuda::getCurrentCUDAStream());
            cudaFree(aux.dispatch_block_counts);
            aux.dispatch_block_counts = nullptr;
            aux.dispatch_block_cap = 0;
        }
        TORCH_CHECK(cudaMalloc(&aux.dispatch_block_counts, need * sizeof(int32_t)) == cudaSuccess, "cudaMalloc dispatch failed");
        aux.dispatch_block_cap = need;
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        moe_disp_hist_e8_kernel, dim3(num_blocks), dim3(256), stream, use_pdl,
        keys.data_ptr<int32_t>(), aux.dispatch_block_counts, N, num_blocks);
    launch_maybe_pdl(
        moe_disp_scan_e8_kernel, dim3(1), dim3(256), stream, use_pdl,
        aux.dispatch_block_counts, offs_out.data_ptr<int32_t>(), num_blocks);
    launch_maybe_pdl(
        moe_disp_scatter_e8_kernel, dim3(num_blocks), dim3(256), stream, use_pdl,
        keys.data_ptr<int32_t>(), aux.dispatch_block_counts,
        order_out.data_ptr<int32_t>(), inv_order_out.data_ptr<int32_t>(), N, num_blocks);
}

// 2-pass zero-mod preshift_rmsnorm for d=768: 1 CTA processes 8 tokens of stream s (grid=(ceil(T/8), Sk)).
// Loads shift[s] and weight ONCE into registers per warp, then processes 8 consecutive tokens -> zero modulo, 8x less shift/weight traffic!
// Sequential 1D grid preshift_rmsnorm for d=768: consecutive warps read/write consecutive HBM rows (no Sk-stride!),
// using Granlund-Montgomery unsigned division to compute row % streams without hardware integer division.
__global__ void preshift_rmsnorm_d768_bf16_seq_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    uint32_t streams,
    uint32_t gm_magic,
    uint32_t gm_shift,
    bool is_pow2,
    float eps) {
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
        uint4* op = reinterpret_cast<uint4*>(out + (int64_t)row * 768);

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
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        uint4 ov0, ov1, ov2;
        __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]);
            ob0[i] = __float22bfloat162_rn(make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y));
            ob1[i] = __float22bfloat162_rn(make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y));
            ob2[i] = __float22bfloat162_rn(make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y));
        }
        op[lane] = ov0;
        op[lane + 32] = ov1;
        op[lane + 64] = ov2;
    }
    SPECENC_PDL_TRIGGER();
}

void preshift_rmsnorm_d768_bf16_v2(
    torch::Tensor x,
    torch::Tensor shift,
    torch::Tensor weight,
    torch::Tensor out,
    double eps,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int64_t rows = x.numel() / 768;
    if (rows == 0) return;
    TORCH_CHECK(rows <= 0x7FFFFFFF && streams >= 1 && streams <= 65535, "preshift_rmsnorm_d768_bf16_v2 bounds");
    uint32_t d = (uint32_t)streams;
    bool is_pow2 = (d & (d - 1u)) == 0;
    uint32_t gm_magic = 0, gm_shift = 0;
    if (!is_pow2) {
        uint32_t l = 0;
        uint32_t v = d - 1u;
        while (v > 0) { v >>= 1; l++; }
        uint64_t m64 = ((1ULL << (32 + l)) + d - 1ULL) / d - (1ULL << 32);
        gm_magic = (uint32_t)m64;
        gm_shift = l - 1u;
    }
    int blocks = (int)((rows + 7) / 8);
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        preshift_rmsnorm_d768_bf16_seq_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        (int32_t)rows, d, gm_magic, gm_shift, is_pow2, (float)eps);
}

// Faster fused residual + RMSNorm + shift + router + top2 for d=768, E=8:
// Uses half-warp (16 threads/row -> 16 rows/CTA, 2x warp parallelism) or BF16x2 vector ops + SMEM router_w!
// Each CTA processes 64 rows (16 half-warps x 4 rows) amortizing SMEM router_w load 2x better.
__global__ void residual_rmsnorm_shift_router_d768_v2_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ router_w,
    const float* __restrict__ shift_logits,
    const float* __restrict__ sel_bias,
    __nv_bfloat16* __restrict__ out_z,
    int32_t* __restrict__ chosen_out,
    float* __restrict__ weights_out,
    int32_t rows,
    int32_t streams,
    float eps) {
    SPECENC_PDL_WAIT();
    __shared__ uint4 smem_rw[8 * 96];  // 12 KB
    __shared__ uint4 smem_nw[96];      // 1.5 KB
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

    int32_t base_row = blockIdx.x * 64 + warp * 8;
    for (int32_t r = 0; r < 8; ++r) {
        int32_t row = base_row + r;
        if (row >= rows) break;
        int32_t s = (streams == 8) ? (row & 7) : (row % streams);
        uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
        const uint4* ap = reinterpret_cast<const uint4*>(add + (int64_t)row * 768);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
        uint4* ozp = reinterpret_cast<uint4*>(out_z + (int64_t)row * 768);

        uint4 xv0 = xp[lane], xv1 = xp[lane + 32], xv2 = xp[lane + 64];
        uint4 av0 = ap[lane], av1 = ap[lane + 32], av2 = ap[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
        const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&av2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);

        uint4 ux0, ux1, ux2;
        __nv_bfloat162* uxb0 = reinterpret_cast<__nv_bfloat162*>(&ux0);
        __nv_bfloat162* uxb1 = reinterpret_cast<__nv_bfloat162*>(&ux1);
        __nv_bfloat162* uxb2 = reinterpret_cast<__nv_bfloat162*>(&ux2);
        float2 f0[4], f1[4], f2[4];
        float sum_sq = 0.0f;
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

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        float scale = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);

        // Store content in BF16x2 so we can use native __hmul2/__hfma2 for the 8 router dot products!
        __nv_bfloat162 cb0[4], cb1[4], cb2[4];
        uint4 zv0, zv1, zv2;
        __nv_bfloat162* zb0 = reinterpret_cast<__nv_bfloat162*>(&zv0);
        __nv_bfloat162* zb1 = reinterpret_cast<__nv_bfloat162*>(&zv1);
        __nv_bfloat162* zb2 = reinterpret_cast<__nv_bfloat162*>(&zv2);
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
            zb0[i] = __float22bfloat162_rn(make_float2(c0.x + sh0.x, c0.y + sh0.y));
            zb1[i] = __float22bfloat162_rn(make_float2(c1.x + sh1.x, c1.y + sh1.y));
            zb2[i] = __float22bfloat162_rn(make_float2(c2.x + sh2.x, c2.y + sh2.y));
        }
        ozp[lane] = zv0;
        ozp[lane + 32] = zv1;
        ozp[lane + 64] = zv2;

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
            float2 fa = __bfloat1622float2(acc);
            float dot = fa.x + fa.y;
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
    }
    SPECENC_PDL_TRIGGER();
}

void residual_rmsnorm_shift_router_d768_v2_bf16(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor norm_w,
    torch::Tensor shift,
    torch::Tensor router_w,
    torch::Tensor shift_logits,
    torch::Tensor sel_bias,
    torch::Tensor out_z,
    torch::Tensor chosen_out,
    torch::Tensor weights_out,
    double eps,
    int64_t streams,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(x.device());
    int32_t rows = (int32_t)(x.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 63) / 64;
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_maybe_pdl(
        residual_rmsnorm_shift_router_d768_v2_bf16_kernel, dim3(blocks), dim3(256), stream, use_pdl,
        reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(add.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(router_w.data_ptr()),
        shift_logits.data_ptr<float>(),
        sel_bias.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_z.data_ptr()),
        chosen_out.data_ptr<int32_t>(),
        weights_out.data_ptr<float>(),
        rows, (int32_t)streams, (float)eps);
}

// 1 warp (32 threads) per row of width 768 (96 uint4s = 3 uint4s/thread).
// 8 warps = 256 threads per CTA -> 8 rows per CTA.
template <bool HAS_ADD, bool WRITE_CONTENT>
__global__ void residual_rmsnorm_shift_d768_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ add,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out_shifted,
    __nv_bfloat16* __restrict__ out_content,
    int32_t rows,
    int32_t streams,
    float eps) {
    SPECENC_PDL_WAIT();
    int32_t warp = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row = blockIdx.x * 8 + warp;
    if (row < rows) {
        int32_t s = (streams == 8) ? (row & 7) : (row % streams);
        uint4* xp = reinterpret_cast<uint4*>(x + (int64_t)row * 768);
        const uint4* wp = reinterpret_cast<const uint4*>(weight);
        const uint4* sp = reinterpret_cast<const uint4*>(shift + (int64_t)s * 768);
        uint4* osp = reinterpret_cast<uint4*>(out_shifted + (int64_t)row * 768);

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
                f0[i] = make_float2(x0.x + d0.x, x0.y + d0.y);
                f1[i] = make_float2(x1.x + d1.x, x1.y + d1.y);
                f2[i] = make_float2(x2.x + d2.x, x2.y + d2.y);
                uxb0[i] = __float22bfloat162_rn(f0[i]);
                uxb1[i] = __float22bfloat162_rn(f1[i]);
                uxb2[i] = __float22bfloat162_rn(f2[i]);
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

        uint4 ov0, ov1, ov2;
        __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov2);
        uint4 cv0, cv1, cv2;
        __nv_bfloat162* cb0 = reinterpret_cast<__nv_bfloat162*>(&cv0);
        __nv_bfloat162* cb1 = reinterpret_cast<__nv_bfloat162*>(&cv1);
        __nv_bfloat162* cb2 = reinterpret_cast<__nv_bfloat162*>(&cv2);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 w1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 w2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            float2 c0 = make_float2(f0[i].x * scale * w0.x, f0[i].y * scale * w0.y);
            float2 c1 = make_float2(f1[i].x * scale * w1.x, f1[i].y * scale * w1.y);
            float2 c2 = make_float2(f2[i].x * scale * w2.x, f2[i].y * scale * w2.y);
            if constexpr (WRITE_CONTENT) {
                cb0[i] = __float22bfloat162_rn(c0);
                cb1[i] = __float22bfloat162_rn(c1);
                cb2[i] = __float22bfloat162_rn(c2);
            }
            ob0[i] = __float22bfloat162_rn(make_float2(c0.x + sh0.x, c0.y + sh0.y));
            ob1[i] = __float22bfloat162_rn(make_float2(c1.x + sh1.x, c1.y + sh1.y));
            ob2[i] = __float22bfloat162_rn(make_float2(c2.x + sh2.x, c2.y + sh2.y));
        }
        osp[lane] = ov0;
        osp[lane + 32] = ov1;
        osp[lane + 64] = ov2;
        if constexpr (WRITE_CONTENT) {
            uint4* ocp = reinterpret_cast<uint4*>(out_content + (int64_t)row * 768);
            ocp[lane] = cv0;
            ocp[lane + 32] = cv1;
            ocp[lane + 64] = cv2;
        }
    }
    SPECENC_PDL_TRIGGER();
}

void residual_rmsnorm_shift_d768_bf16(
    torch::Tensor x,
    torch::Tensor add,
    torch::Tensor weight,
    torch::Tensor shift,
    torch::Tensor out_shifted,
    torch::Tensor out_content,
    double eps,
    int64_t streams,
    bool has_add,
    bool write_content,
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
    __nv_bfloat16* os_ptr = reinterpret_cast<__nv_bfloat16*>(out_shifted.data_ptr());
    __nv_bfloat16* oc_ptr = write_content ? reinterpret_cast<__nv_bfloat16*>(out_content.data_ptr()) : os_ptr;
    auto go = [&](auto fn) {
        launch_maybe_pdl(
            fn, dim3(blocks), dim3(256), stream, use_pdl,
            x_ptr, a_ptr, w_ptr, s_ptr, os_ptr, oc_ptr,
            rows, (int32_t)streams, (float)eps);
    };
    if (has_add && write_content) go(residual_rmsnorm_shift_d768_bf16_kernel<true, true>);
    else if (has_add && !write_content) go(residual_rmsnorm_shift_d768_bf16_kernel<true, false>);
    else if (!has_add && write_content) go(residual_rmsnorm_shift_d768_bf16_kernel<false, true>);
    else go(residual_rmsnorm_shift_d768_bf16_kernel<false, false>);
}

// Fuses MoE combine (dense [+ residual] + w0*y0 + w1*y1) with NEXT block's norm_self(x_new) + next_self_shift!
template <bool HAS_RES>
__global__ void moe_combine_next_norm_d768_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ inv_order,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_shift,
    __nv_bfloat16* __restrict__ out_x,
    __nv_bfloat16* __restrict__ out_next_shifted,
    int32_t rows,
    int32_t streams,
    float eps) {
    SPECENC_PDL_WAIT();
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
        const uint4* rp = reinterpret_cast<const uint4*>(residual + (int64_t)row * 768);
        uint4* oxp = reinterpret_cast<uint4*>(out_x + (int64_t)row * 768);

        uint4 a0 = y0p[lane], a1 = y0p[lane + 32], a2 = y0p[lane + 64];
        uint4 b0 = y1p[lane], b1 = y1p[lane + 32], b2 = y1p[lane + 64];
        uint4 d0 = dp[lane],  d1 = dp[lane + 32],  d2 = dp[lane + 64];
        uint4 r0, r1, r2;
        if constexpr (HAS_RES) {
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
        uint4* onp = reinterpret_cast<uint4*>(out_next_shifted + (int64_t)row * 768);
        uint4 wv0 = wp[lane], wv1 = wp[lane + 32], wv2 = wp[lane + 64];
        uint4 sv0 = sp[lane], sv1 = sp[lane + 32], sv2 = sp[lane + 64];
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv2);
        const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
        const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
        uint4 ov0, ov1, ov2;
        __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 nw0 = __bfloat1622float2(wb0[i]), sh0 = __bfloat1622float2(sb0[i]);
            float2 nw1 = __bfloat1622float2(wb1[i]), sh1 = __bfloat1622float2(sb1[i]);
            float2 nw2 = __bfloat1622float2(wb2[i]), sh2 = __bfloat1622float2(sb2[i]);
            ob0[i] = __float22bfloat162_rn(make_float2(f0[i].x * scale * nw0.x + sh0.x, f0[i].y * scale * nw0.y + sh0.y));
            ob1[i] = __float22bfloat162_rn(make_float2(f1[i].x * scale * nw1.x + sh1.x, f1[i].y * scale * nw1.y + sh1.y));
            ob2[i] = __float22bfloat162_rn(make_float2(f2[i].x * scale * nw2.x + sh2.x, f2[i].y * scale * nw2.y + sh2.y));
        }
        onp[lane] = ov0;
        onp[lane + 32] = ov1;
        onp[lane + 64] = ov2;
    }
    SPECENC_PDL_TRIGGER();
}

void moe_combine_next_norm_d768_bf16(
    torch::Tensor y_sorted,
    torch::Tensor inv_order,
    torch::Tensor weights,
    torch::Tensor dense,
    torch::Tensor residual,
    torch::Tensor next_norm_w,
    torch::Tensor next_shift,
    torch::Tensor out_x,
    torch::Tensor out_next_shifted,
    double eps,
    int64_t streams,
    bool has_residual,
    bool use_pdl) {
    c10::cuda::CUDAGuard device_guard(dense.device());
    int32_t rows = (int32_t)(dense.numel() / 768);
    if (rows == 0) return;
    int blocks = (rows + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* res_p = reinterpret_cast<const __nv_bfloat16*>(has_residual ? residual.data_ptr() : dense.data_ptr());
    if (has_residual) {
        launch_maybe_pdl(
            moe_combine_next_norm_d768_bf16_kernel<true>, dim3(blocks), dim3(256), stream, use_pdl,
            reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
            inv_order.data_ptr<int32_t>(),
            weights.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
            res_p,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(next_shift.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_next_shifted.data_ptr()),
            rows, (int32_t)streams, (float)eps);
    } else {
        launch_maybe_pdl(
            moe_combine_next_norm_d768_bf16_kernel<false>, dim3(blocks), dim3(256), stream, use_pdl,
            reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
            inv_order.data_ptr<int32_t>(),
            weights.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dense.data_ptr()),
            res_p,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(next_shift.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_x.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_next_shifted.data_ptr()),
            rows, (int32_t)streams, (float)eps);
    }
}

// Single-kernel top-2 router for E == 8 experts: softmax(logits + shift_logits), top2(logits + shift_logits + bias), renormalize.
// 5-in-1 fused FFN pre-pass for width=768, experts=8:
// x += add; content = RMSNorm(x) * norm_w; z = content + shift;
// logits = content @ router_w^T + shift_logits; chosen, weights = top2_softmax(logits, sel_bias).
// Loads router_w [8, 768] (12 KB) once into SMEM per CTA of 32 rows (8 warps x 4 rows/warp).
void cublaslt_gemm_gelu_out(torch::Tensor a, torch::Tensor b_t, torch::Tensor out) {
    c10::cuda::CUDAGuard device_guard(a.device());
    TORCH_CHECK(a.is_contiguous() && b_t.is_contiguous() && out.is_contiguous());
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b_t.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
    int64_t M = a.size(0), K = a.size(1), N = b_t.size(0);
    TORCH_CHECK(out.size(0) == M && out.size(1) == N);
    if (M == 0 || N == 0) return;
    int dev = a.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    run_cublaslt_gemm_ptr(
        handle, stream, dev, aux.ws[0],
        a.data_ptr(), b_t.data_ptr(), out.data_ptr(),
        M, N, K, true, true);
}

void cublaslt_gemm_out(torch::Tensor a, torch::Tensor b_t, torch::Tensor out) {
    c10::cuda::CUDAGuard device_guard(a.device());
    TORCH_CHECK(a.is_contiguous() && b_t.is_contiguous() && out.is_contiguous());
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b_t.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
    int64_t M = a.size(0), K = a.size(1), N = b_t.size(0);
    TORCH_CHECK(out.size(0) == M && out.size(1) == N);
    if (M == 0 || N == 0) return;
    int dev = a.device().index();
    auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    AuxStreams& aux = get_tl_aux(dev);
    run_cublaslt_gemm_ptr(
        handle, stream, dev, aux.ws[0],
        a.data_ptr(), b_t.data_ptr(), out.data_ptr(),
        M, N, K, false, true);
}

torch::Tensor cublaslt_gemm_gelu(torch::Tensor a, torch::Tensor b_t) {
    c10::cuda::CUDAGuard device_guard(a.device());
    TORCH_CHECK(a.is_contiguous() && b_t.is_contiguous());
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b_t.scalar_type() == at::kBFloat16);
    int64_t M = a.size(0), K = a.size(1), N = b_t.size(0);
    auto out = torch::empty({M, N}, a.options());
    if (M == 0 || N == 0) return out;
    cublaslt_gemm_gelu_out(a, b_t, out);
    return out;
}
"""


def pdl_enabled(device: torch.device) -> bool:
    if os.environ.get("SPECENC_ENABLE_PDL", "0") != "1":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 9


def get_ops():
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
                name="specenc_cuda_ops_bf16_clean3",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "inplace_gelu_bf16",
                    "moe_gather_bf16",
                    "moe_combine_add_bf16",
                    "qknorm_rope_inplace_bf16",
                    "depth_readout_unit_rms_bf16",
                    "kv_epilogue_rope_store_bf16",
                    "cublaslt_gemm_gelu",
                    "cublaslt_gemm_gelu_out",
                    "cublaslt_gemm_out",
                    "moe_cublaslt_ffn_bf16",
                    "preshift_rmsnorm_d768_bf16_v2",
                    "residual_rmsnorm_shift_d768_bf16",
                    "moe_combine_next_norm_d768_bf16",
                    "residual_rmsnorm_shift_router_d768_v2_bf16",
                    "rmsnorm_bf16",
                    "expand_init_norm_d768_bf16",
                    "rope_tables_cuda",
                    "rope_inv_freq_full_cuda",
                    "moe_dispatch_e8_cuda",
                ],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                extra_ldflags=["-lcublasLt"],
                verbose=False,
            )
        except Exception as exc:
            import sys
            print(f"[specenc._cuda_ops] JIT compile failed: {exc}", file=sys.stderr, flush=True)
            _FAILED = True
            return None
    return _MOD
