#pragma once

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace flashpatch {

// ---------------------------------------------------------------------------
// Butterfly warp reduce: result lands in EVERY lane (not just lane 0).
// Required because all 32 lanes need the full dot product to update their
// slice of the output accumulator in the online-softmax loop.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int mask = warpSize / 2; mask > 0; mask >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, mask);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int mask = warpSize / 2; mask > 0; mask >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    return val;
}

// ---------------------------------------------------------------------------
// Online-softmax state helpers (used by host-side unit tests if needed).
// The kernel inlines the update directly for better instruction scheduling.
// ---------------------------------------------------------------------------
struct OnlineSoftmaxState {
    float max_val;
    float sum;
};

__device__ __forceinline__ OnlineSoftmaxState init_online_softmax() {
    return {-CUDART_INF_F, 0.0f};
}

__device__ __forceinline__ void online_softmax_update(
    OnlineSoftmaxState& state, float score)
{
    const float new_max   = fmaxf(state.max_val, score);
    const float old_scale = __expf(state.max_val - new_max);
    const float new_scale = __expf(score          - new_max);
    state.sum     = state.sum * old_scale + new_scale;
    state.max_val = new_max;
}

}  // namespace flashpatch
