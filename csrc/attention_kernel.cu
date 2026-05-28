#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "online_softmax.cuh"

namespace flashpatch {

static constexpr int WARP_SIZE = 32;
static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int THREADS_PER_BLOCK = WARP_SIZE * WARPS_PER_BLOCK;

// TILE_KV chosen so that K+V shared memory stays at ~32 KB regardless of HEAD_DIM.
// Formula: 2 * TILE_KV * HEAD_DIM * sizeof(fp16) == 32768 bytes
//   HEAD_DIM=32:  TILE_KV=256  (but cap at 256)
//   HEAD_DIM=64:  TILE_KV=128
//   HEAD_DIM=128: TILE_KV=64
//   HEAD_DIM=256: TILE_KV=32
template <int HEAD_DIM> struct tile_kv_for { static constexpr int value = 16384 / HEAD_DIM; };

// Each thread handles (HEAD_DIM / WARP_SIZE) dimensions.
// HEAD_DIM must be a multiple of WARP_SIZE (32). Minimum supported: 32.
template <int HEAD_DIM> struct dims_per_lane { static constexpr int value = HEAD_DIM / WARP_SIZE; };

// ---------------------------------------------------------------------------
// Core kernel
//
// Grid:  (ceil(q_len / WARPS_PER_BLOCK),  batch * heads)
// Block: THREADS_PER_BLOCK = 128 threads (4 warps)
//
// Warp assignment:
//   warp w within the block handles Q token  q_tile_base + w.
//
// Shared memory layout (fp16, no padding for Phase 1):
//   [0 .. TILE_KV*HEAD_DIM)          K tile
//   [TILE_KV*HEAD_DIM .. 2*..  )     V tile
// ---------------------------------------------------------------------------
template <typename scalar_t, int HEAD_DIM, bool CAUSAL>
__global__ void flash_patch_attn_kernel(
    const scalar_t* __restrict__ Q,   // [B*H, q_len, HEAD_DIM]
    const scalar_t* __restrict__ K,   // [B*H, kv_len, HEAD_DIM]
    const scalar_t* __restrict__ V,   // [B*H, kv_len, HEAD_DIM]
          scalar_t* __restrict__ O,   // [B*H, q_len, HEAD_DIM]
    int q_len,
    int kv_len,
    float scale)
{
    constexpr int TILE_KV    = tile_kv_for<HEAD_DIM>::value;
    constexpr int DPL        = dims_per_lane<HEAD_DIM>::value;  // dims per lane

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Which Q token does this warp own?
    const int q_tile_base = blockIdx.x * WARPS_PER_BLOCK;
    const int q_idx       = q_tile_base + warp_id;
    const int bh          = blockIdx.y;   // linearised batch*heads index

    // Shared memory: two fp16 tiles (K and V).
    // The kernel is launched with shared_bytes = 2 * TILE_KV * HEAD_DIM * sizeof(scalar_t).
    extern __shared__ char smem_raw[];
    scalar_t* smem_K = reinterpret_cast<scalar_t*>(smem_raw);
    scalar_t* smem_V = smem_K + TILE_KV * HEAD_DIM;

    // Base pointers into Q / K / V / O for this (batch, head) pair.
    const scalar_t* Q_bh = Q + bh * q_len  * HEAD_DIM;
    const scalar_t* K_bh = K + bh * kv_len * HEAD_DIM;
    const scalar_t* V_bh = V + bh * kv_len * HEAD_DIM;
          scalar_t* O_bh = O + bh * q_len  * HEAD_DIM;

    // -----------------------------------------------------------------------
    // Load Q for this warp's token into registers (DPL floats per lane).
    // Warps with q_idx >= q_len have no output to write but must still
    // participate in __syncthreads() during tile loading below.
    // -----------------------------------------------------------------------
    const bool valid_q = (q_idx < q_len);

    float q_reg[DPL];
    if (valid_q) {
        const scalar_t* q_ptr = Q_bh + q_idx * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < DPL; ++i)
            q_reg[i] = (float)q_ptr[lane_id * DPL + i];
    }

    // Per-warp online-softmax state + output accumulator (all in registers).
    float acc[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; ++i) acc[i] = 0.0f;

    float m_val = -CUDART_INF_F;   // running max
    float l_val =  0.0f;           // running denominator

    // -----------------------------------------------------------------------
    // Iterate over KV tiles.
    // All threads in the block participate in loading; only valid warps compute.
    // -----------------------------------------------------------------------
    const int num_tiles = (kv_len + TILE_KV - 1) / TILE_KV;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int kv_tile_base = tile * TILE_KV;

        // ---- Collaborative load of K and V tiles (all 128 threads) ----
        const int tile_elems = TILE_KV * HEAD_DIM;
        for (int idx = threadIdx.x; idx < tile_elems; idx += THREADS_PER_BLOCK) {
            const int row = idx / HEAD_DIM;
            const int col = idx % HEAD_DIM;
            const int global_kv = kv_tile_base + row;
            if (global_kv < kv_len) {
                smem_K[row * HEAD_DIM + col] = K_bh[global_kv * HEAD_DIM + col];
                smem_V[row * HEAD_DIM + col] = V_bh[global_kv * HEAD_DIM + col];
            } else {
                smem_K[row * HEAD_DIM + col] = scalar_t(0);
                smem_V[row * HEAD_DIM + col] = scalar_t(0);
            }
        }
        __syncthreads();  // K/V tiles ready

        // ---- Each warp processes its Q token against this KV tile ----
        // NOTE: No early-exit via `continue` here — all threads must reach both
        // __syncthreads() calls every iteration to avoid sync divergence.
        // The causal mask is applied per-token inside the j loop.
        if (valid_q) {
            const int tile_kv_count = min(TILE_KV, kv_len - kv_tile_base);
            for (int j = 0; j < tile_kv_count; ++j) {
                const int global_j = kv_tile_base + j;

                // Causal mask: skip future positions.
                if constexpr (CAUSAL) {
                    if (global_j > q_idx) break;
                }

                // Compute Q · K[j] — each lane contributes DPL partial products.
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < DPL; ++i)
                    partial += q_reg[i] * (float)smem_K[j * HEAD_DIM + lane_id * DPL + i];

                // Butterfly warp-reduce: every lane ends up with the full dot product.
                partial = warp_reduce_sum(partial);
                const float score = partial * scale;

                // Online-softmax update.
                const float new_m    = fmaxf(m_val, score);
                const float exp_diff = __expf(m_val - new_m);  // rescale old acc
                const float exp_sc   = __expf(score - new_m);

                #pragma unroll
                for (int i = 0; i < DPL; ++i)
                    acc[i] = acc[i] * exp_diff
                           + exp_sc * (float)smem_V[j * HEAD_DIM + lane_id * DPL + i];

                l_val = l_val * exp_diff + exp_sc;
                m_val = new_m;
            }
        }

        __syncthreads();  // Guard before overwriting smem on the next tile
    }

    // -----------------------------------------------------------------------
    // Write output.
    // -----------------------------------------------------------------------
    if (valid_q) {
        const float inv_l = 1.0f / l_val;
        scalar_t* o_ptr = O_bh + q_idx * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < DPL; ++i)
            o_ptr[lane_id * DPL + i] = (scalar_t)(acc[i] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// Launch wrapper — called from dispatch.cuh
// ---------------------------------------------------------------------------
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
    cudaStream_t stream)
{
    constexpr int TILE_KV     = tile_kv_for<HEAD_DIM>::value;
    constexpr int shared_bytes = 2 * TILE_KV * HEAD_DIM * sizeof(scalar_t);

    const dim3 grid(
        (q_len + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
        batch_heads);
    const dim3 block(THREADS_PER_BLOCK);

    flash_patch_attn_kernel<scalar_t, HEAD_DIM, CAUSAL>
        <<<grid, block, shared_bytes, stream>>>(
            Q, K, V, O, q_len, kv_len, scale);
}

// ---------------------------------------------------------------------------
// Explicit instantiations
// ---------------------------------------------------------------------------
#define INST(T, D)                                                        \
  template void launch_attention_forward<T, D, false>(                   \
      const T*, const T*, const T*, T*, int, int, int, float, cudaStream_t); \
  template void launch_attention_forward<T, D, true>(                    \
      const T*, const T*, const T*, T*, int, int, int, float, cudaStream_t)

INST(at::Half,      32);
INST(at::Half,      64);
INST(at::Half,     128);
INST(at::Half,     256);
INST(at::BFloat16,  32);
INST(at::BFloat16,  64);
INST(at::BFloat16, 128);
INST(at::BFloat16, 256);

#undef INST

}  // namespace flashpatch
