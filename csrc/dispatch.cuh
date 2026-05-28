#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

namespace flashpatch {

// Forward declaration — defined (and instantiated) in attention_kernel.cu.
template <typename scalar_t, int HEAD_DIM, bool CAUSAL>
void launch_attention_forward(
    const scalar_t* Q,
    const scalar_t* K,
    const scalar_t* V,
          scalar_t* O,
    int batch_heads,
    int q_len,
    int kv_len,
    float scale,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Dispatch: dtype → scalar_t, head_dim → HEAD_DIM, causal → bool template.
// ---------------------------------------------------------------------------
template <typename scalar_t>
void dispatch_head_dim(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    float scale,
    bool causal)
{
    // Tensors arrive as [B*H, N, D] (reshaped in launcher.cpp).
    const int batch_heads = q.size(0);
    const int q_len       = q.size(1);
    const int kv_len      = k.size(1);
    const int head_dim    = q.size(2);
    const auto stream     = at::cuda::getCurrentCUDAStream();

    const scalar_t* qp = q.data_ptr<scalar_t>();
    const scalar_t* kp = k.data_ptr<scalar_t>();
    const scalar_t* vp = v.data_ptr<scalar_t>();
          scalar_t* op = out.data_ptr<scalar_t>();

#define DISPATCH_DIM_CAUSAL(D, C)                                          \
    launch_attention_forward<scalar_t, D, C>(                              \
        qp, kp, vp, op, batch_heads, q_len, kv_len, scale, stream)

#define DISPATCH_DIM(D)                       \
    if (causal) { DISPATCH_DIM_CAUSAL(D, true); } \
    else         { DISPATCH_DIM_CAUSAL(D, false); }

    switch (head_dim) {
        case  32: DISPATCH_DIM( 32); break;
        case  64: DISPATCH_DIM( 64); break;
        case 128: DISPATCH_DIM(128); break;
        case 256: DISPATCH_DIM(256); break;
        default:
            TORCH_CHECK(false,
                "flashpatch: head_dim must be 32, 64, 128, or 256, got ", head_dim);
    }

#undef DISPATCH_DIM
#undef DISPATCH_DIM_CAUSAL
}

inline void dispatch_attention_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    float scale,
    bool causal)
{
    if (q.scalar_type() == at::kHalf)
        dispatch_head_dim<at::Half>(q, k, v, out, scale, causal);
    else if (q.scalar_type() == at::kBFloat16)
        dispatch_head_dim<at::BFloat16>(q, k, v, out, scale, causal);
    else
        TORCH_CHECK(false, "flashpatch: only float16 and bfloat16 are supported");
}

}  // namespace flashpatch
