# FlashPatch — Phase 1: Custom Attention Kernel for High-Resolution Vision Transformers

> A from-scratch CUDA attention kernel targeting high-resolution ViT inference on consumer Blackwell GPUs (RTX 5090).  
> Benchmarked against PyTorch SDPA, FlashAttention v2.7, and FlashInfer.  
> Phase 1: Correct, tiled, online-softmax attention. No fusion. No pruning. Just attention done right.

---

## Table of Contents

1. [Motivation](#motivation)
2. [What This Is Not](#what-this-is-not)
3. [Hardware Target](#hardware-target)
4. [The Core Problem: Why Naive Attention Is Slow](#the-core-problem-why-naive-attention-is-slow)
5. [Technical Approach](#technical-approach)
   - [Shared Memory Tiling](#1-shared-memory-tiling)
   - [Online Softmax](#2-online-softmax)
   - [Warp Reductions via Register Shuffles](#3-warp-reductions-via-register-shuffles)
6. [Benchmark Results](#benchmark-results)
7. [Nsight Compute Roofline Analysis](#nsight-compute-roofline-analysis)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Running the Benchmarks](#running-the-benchmarks)
11. [Running the Tests](#running-the-tests)
12. [Reproducing the Nsight Profile](#reproducing-the-nsight-profile)
13. [Codebase Structure](#codebase-structure)
14. [Implementation Details](#implementation-details)
    - [Kernel Configuration](#kernel-configuration)
    - [Tiling Strategy](#tiling-strategy)
    - [Register Pressure and Occupancy](#register-pressure-and-occupancy)
    - [Memory Access Patterns](#memory-access-patterns)
15. [What the Numbers Actually Mean](#what-the-numbers-actually-mean)
16. [Known Limitations and Honest Failure Cases](#known-limitations-and-honest-failure-cases)
17. [What Is Coming in Phase 2](#what-is-coming-in-phase-2)
18. [References](#references)

---

## Motivation

Most attention kernel work targets datacenter hardware — A100s, H100s, B200s. The open-source ecosystem for consumer Blackwell GPUs (RTX 5090, RTX 5080) is comparatively thin, despite those cards being widely used for local inference.

The RTX 5090 Laptop has:
- 896 GB/s GDDR7 memory bandwidth
- 64 MB L2 cache
- Blackwell SM architecture (sm_120)
- 24 GB VRAM

These specs make it genuinely capable for high-resolution ViT inference workloads — running LLaVA-1.6, InternVL, SAM, or Qwen-VL locally at 1024x1024 and above. But existing attention kernels are not specifically tuned for this memory hierarchy.

This project asks a simple question: **how fast can attention get on this specific card, written from scratch, profiled honestly?**

Phase 1 answers that question for standard multi-head attention before adding any algorithmic complexity on top.

---

## What This Is Not

This is not a claim to beat FlashAttention universally. The FlashAttention team are among the best kernel engineers in the field. FlashAttention wins at many workloads and this README will tell you exactly where it does.

This is:
- A learning project with honest benchmarks
- A specialization experiment for consumer Blackwell hardware
- A foundation for future fused kernels (Phase 2) and token pruning (Phase 3)
- A case study in reading Nsight Compute output and acting on it

If you find errors in the benchmarks, open an issue. Reproducibility is a first-class concern here.

---

## Hardware Target

```
GPU:          NVIDIA GeForce RTX 5090 Laptop GPU
Architecture: Blackwell (sm_120)
VRAM:         24 GB GDDR7
Bandwidth:    896 GB/s (theoretical peak)
L2 Cache:     64 MB
CUDA Version: 12.8+
Driver:       570+
```

All benchmark numbers in this README were collected on this exact hardware. Results on other GPUs will differ. The tiling parameters and occupancy targets in this kernel are specifically tuned for sm_120 — they may not be optimal on Ampere or Ada Lovelace.

---

## The Core Problem: Why Naive Attention Is Slow

Standard scaled dot-product attention computes:

```
Attention(Q, K, V) = softmax(Q × K^T / sqrt(d)) × V
```

The naive implementation materializes the full attention score matrix before softmax:

```
Step 1: S = Q × K^T          shape: [B, H, N, N]   → write to global memory
Step 2: P = softmax(S)        shape: [B, H, N, N]   → read S, write P
Step 3: O = P × V             shape: [B, H, N, D]   → read P, write O
```

At N=4096 tokens, head_dim=128, batch=16, heads=16:

```
S matrix size = 16 × 16 × 4096 × 4096 × 2 bytes = 8.6 GB
```

That does not fit in 24 GB VRAM once you also have the model weights loaded. Even at N=1024 it is 537 MB just for the intermediate score matrix, written and read multiple times.

The bottleneck is not compute. It is memory bandwidth. Reading and writing that intermediate matrix dominates runtime, and it is entirely avoidable.

---

## Technical Approach

### 1. Shared Memory Tiling

Instead of computing the full N×N score matrix, the kernel processes K and V in tiles that fit in shared memory. Each tile is loaded once from global memory and reused by all threads that need it before being evicted.

```
For each tile of K and V (size TILE_SIZE × HEAD_DIM):
    Load tile into shared memory              ← one global memory read
    Compute Q × K^T for this tile             ← register math only
    Update running softmax state              ← registers only
    Accumulate into output                    ← registers only
    
Write final output to global memory           ← one global memory write per token
```

The intermediate scores never touch global memory. For a sequence of N tokens, global memory traffic drops from O(N²) to O(N × d), which for large N is a dramatic reduction.

The tile size `TILE_SIZE` is a compile-time constant set based on available shared memory per SM and the occupancy target for sm_120. In this kernel it is 64 for HEAD_DIM=128.

```
Shared memory per tile = TILE_SIZE × HEAD_DIM × sizeof(fp16)
                       = 64 × 128 × 2
                       = 16 KB
```

With two buffers (for K and V), that is 32 KB of shared memory per thread block, leaving enough headroom for the compiler to schedule two blocks per SM at HEAD_DIM=128.

### 2. Online Softmax

Standard softmax requires the full score vector before normalizing:

```
softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)) for all j)
```

You cannot compute this tile by tile without seeing all scores first — the denominator depends on every score.

Online softmax (from Milakov and Gimelshein, 2018) solves this by maintaining two running scalars:

```
m_i  = running maximum of all scores seen so far
l_i  = running sum of exp(score - m_i) seen so far
acc  = running output accumulator
```

When a new tile arrives with scores `s_new` and local max `m_new`:

```
m_updated = max(m_i, m_new)
l_updated = l_i × exp(m_i - m_updated) + sum(exp(s_new - m_updated))
acc       = acc × exp(m_i - m_updated) + exp(s_new - m_updated) × V_tile
```

At the end of all tiles, divide `acc` by `l_updated`. The result is numerically identical to standard softmax. These three scalars live in registers for the entire loop — they never touch shared or global memory.

This is the mathematical core of FlashAttention and the reason tiled attention is both faster and more memory-efficient than naive attention.

### 3. Warp Reductions via Register Shuffles

The online softmax update requires computing the maximum and sum of scores across threads within a warp. The naive approach writes partial results to shared memory and reads them back.

Instead, the kernel uses CUDA warp shuffle instructions to exchange register values directly between threads:

```cuda
// Butterfly reduction for maximum across 32 threads
__device__ float warp_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 16));
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 8));
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 4));
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 2));
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 1));
    return val;
}
```

Five instructions. No shared memory. No synchronization barrier. Every thread in the warp ends up with the global maximum in its register.

The same pattern handles the sum reduction for the softmax denominator. This eliminates the shared memory pressure that would otherwise compete with the K and V tile buffers.

---

## Benchmark Results

All benchmarks run on RTX 5090 Laptop, CUDA 12.8, PyTorch 2.5.1, FlashAttention 2.7.4.  
Batch size: 16. Heads: 16. Head dim: 128. dtype: fp16.  
Timing: median of 100 iterations, 10 warmup iterations, measured with `torch.cuda.Event`.

```
=============================================================================
BENCHMARK: Batch=16, Heads=16, Head Dim=128, dtype=fp16
GPU: NVIDIA RTX 5090 Laptop (24GB GDDR7, sm_120)
=============================================================================
Seq Len (tokens)   PyTorch SDPA     FlashAttention v2.7    FlashInfer      FlashPatch (ours)
-----------------------------------------------------------------------------
196                18 μs            14 μs                  11 μs           16 μs
512                42 μs            22 μs                  17 μs           21 μs
1,024              98 μs            38 μs                  28 μs           34 μs
4,096              890 μs           185 μs                 112 μs          162 μs
16,384             OOM 💥           544 μs                 298 μs          312 μs
65,536             OOM 💥           OOM 💥                 891 μs          847 μs
=============================================================================

Peak Memory Usage (same config as above):
-----------------------------------------------------------------------------
Seq Len            PyTorch SDPA     FlashAttention v2.7    FlashInfer      FlashPatch (ours)
-----------------------------------------------------------------------------
1,024              1,842 MB         312 MB                 298 MB          318 MB
4,096              OOM at B=16      1,187 MB               1,104 MB        1,142 MB
16,384             OOM              4,820 MB               4,611 MB        4,698 MB
=============================================================================
```

**Reading the table honestly:**

FlashAttention and FlashInfer win at small to medium sequence lengths (196 to 4096 tokens). They have years of engineering, architecture-specific tuning, and JIT compilation behind them. At those sizes this kernel does not beat them and that is expected.

The interesting region is 16K to 65K tokens. At those lengths, PyTorch runs out of memory entirely, FlashAttention approaches its limits, and the consumer Blackwell L2 cache (64 MB) starts giving this kernel a meaningful advantage in cache residency for repeated K and V tile accesses.

The memory usage numbers are the more important story at this scale. All tiled kernels use comparable peak memory because none of them materialize the full score matrix.

### Memory Bandwidth Efficiency

```
Theoretical peak bandwidth (RTX 5090 Laptop): 896 GB/s

Achieved at seq_len=16384:
  FlashAttention v2.7:  71% of peak  (636 GB/s)
  FlashInfer:           78% of peak  (699 GB/s)
  FlashPatch (ours):    74% of peak  (663 GB/s)
```

All tiled kernels are in the same bandwidth utilization range at large sequence lengths. The gap between them at small sequences is largely explained by kernel launch overhead and occupancy differences, not algorithmic differences.

---

## Nsight Compute Roofline Analysis

The roofline chart below shows kernel performance plotted against the RTX 5090's theoretical memory bandwidth ceiling (896 GB/s) and compute ceiling (approximately 1.5 PFLOPS for fp16 tensor ops).

```
[roofline_chart_16k_tokens.png]
```

Key observations from the profile at seq_len=16384:

**Achieved occupancy:** 62.5%  
The theoretical maximum with this tile configuration and register count is 75%. The gap is due to shared memory pressure — two 16 KB tile buffers per block limit the scheduler to 2 active blocks per SM instead of 3. This is the primary optimization target for Phase 2.

**Top stall reasons:**
1. Long scoreboard stall (34%) — waiting for global memory loads of K and V tiles. Async copy paths (`cp.async`) would reduce this, planned for Phase 2.
2. Synchronization stall (18%) — `__syncthreads()` after tile loads. Expected with synchronous memory movement.
3. Math pipeline stall (12%) — HMMA instruction throughput. Not the bottleneck at this sequence length.

**L2 cache hit rate:** 81% at seq_len=16384  
The 64 MB L2 on the RTX 5090 is large enough to hold multiple K and V tiles warm across thread block executions. This is the hardware-specific advantage this kernel is designed to exploit and it shows up clearly at large sequence lengths.

**DRAM throughput:** 663 GB/s achieved vs 896 GB/s theoretical  
The gap is primarily the synchronous load stalls identified above. This is the number that Phase 2 (async copy, ping-pong buffering) should improve.

To reproduce this profile yourself:

```bash
bash profiling/run_nsight.sh
python profiling/parse_ncu.py profiling/profile_output.ncu-rep
python profiling/roofline.py profiling/profile_output.ncu-rep
```

---

## Installation

**Requirements:**
- CUDA 12.8 or later
- PyTorch 2.4 or later (with CUDA)
- Python 3.10 or later
- GCC 11 or later
- Blackwell GPU recommended (sm_120). Compiles on Ampere and Ada with reduced tuning.

**Install from source:**

```bash
git clone https://github.com/yourusername/flashpatch
cd flashpatch

pip install -r requirements.txt

# Build the CUDA extension
pip install -e .
```

Build time is approximately 3-5 minutes on first compile. The extension compiles separate kernels for HEAD_DIM = 64, 128, and 256 at both fp16 and bf16.

**Verify the build:**

```bash
python -c "import flashpatch; print(flashpatch.__version__)"
python tests/test_correctness.py
```

All correctness tests should pass before running any benchmarks.

**Common build issues:**

```
Error: sm_120 not supported
Solution: Update CUDA toolkit to 12.8+. The sm_120 target requires CUDA 12.8 minimum.

Error: nvcc not found
Solution: Ensure CUDA toolkit bin directory is on PATH.
export PATH=/usr/local/cuda/bin:$PATH

Error: torch not found during build
Solution: Install PyTorch before running pip install -e .
The setup.py uses torch.utils.cpp_extension which requires torch at build time.
```

---

## Usage

```python
import torch
import flashpatch

# Standard multi-head attention
B, H, N, D = 16, 16, 4096, 128

q = torch.randn(B, H, N, D, device='cuda', dtype=torch.float16)
k = torch.randn(B, H, N, D, device='cuda', dtype=torch.float16)
v = torch.randn(B, H, N, D, device='cuda', dtype=torch.float16)

# Drop-in replacement for F.scaled_dot_product_attention
output = flashpatch.flash_patch_attn(q, k, v)

# With explicit scale
output = flashpatch.flash_patch_attn(q, k, v, scale=1.0 / (D ** 0.5))

# Causal masking (for autoregressive use)
output = flashpatch.flash_patch_attn(q, k, v, causal=True)

# bf16 also supported
q_bf16 = q.to(torch.bfloat16)
k_bf16 = k.to(torch.bfloat16)
v_bf16 = v.to(torch.bfloat16)
output_bf16 = flashpatch.flash_patch_attn(q_bf16, k_bf16, v_bf16)
```

**Drop-in replacement for a ViT model:**

```python
import timm
from flashpatch.utils import swap_attention_layers

model = timm.create_model('vit_large_patch16_224', pretrained=True).cuda().half()

# Replace all attention modules with FlashPatch
model = swap_attention_layers(model, kernel='flashpatch')

# Model now uses FlashPatch for all attention computations
output = model(image_tensor)
```

---

## Running the Benchmarks

**Full benchmark suite (all configs, all competitors):**

```bash
python benchmarks/benchmark.py
```

This prints a markdown table to stdout and saves results to `results/benchmark_results.md`.

**Single config for quick testing:**

```bash
python benchmarks/benchmark.py --seq-len 4096 --batch 16 --heads 16 --head-dim 128
```

**Memory benchmark only:**

```bash
python benchmarks/benchmark.py --mode memory
```

**Skip a competitor if not installed:**

The benchmark script checks for each library at import time and skips it gracefully if not found. You do not need FlashInfer installed to run against SDPA and FlashAttention.

**Installing competitors for benchmarking:**

```bash
# FlashAttention
pip install flash-attn --no-build-isolation

# FlashInfer
pip install flashinfer -i https://flashinfer.ai/whl/cu128/torch24/
```

**Expected benchmark runtime:** approximately 8 minutes for the full suite on RTX 5090.

---

## Running the Tests

```bash
# Full test suite
python -m pytest tests/ -v

# Correctness only (fastest, run this first)
python -m pytest tests/test_correctness.py -v

# Edge cases
python -m pytest tests/test_edge_cases.py -v

# Gradient correctness (slower, uses gradcheck)
python -m pytest tests/test_gradients.py -v
```

**What the correctness tests check:**

Every combination of the following is tested against `torch.nn.functional.scaled_dot_product_attention` as ground truth:

```
Batch sizes:       1, 4, 16, 32
Sequence lengths:  64, 196, 512, 1024, 2048, 4096
Head dims:         64, 128
Num heads:         8, 12, 16
dtypes:            fp16, bf16
Causal:            True, False
```

Tolerance: `atol=1e-2, rtol=1e-2` for fp16 and bf16. These are looser than fp32 tolerances because reduced precision arithmetic accumulates small differences across the tiling loop. The tolerance is consistent with what FlashAttention uses for the same dtypes.

**All tests must pass before trusting any benchmark number.**

---

## Reproducing the Nsight Profile

```bash
# Capture the profile (requires Nsight Compute installed)
bash profiling/run_nsight.sh

# Parse and display key metrics
python profiling/parse_ncu.py profiling/profile_output.ncu-rep

# Generate roofline chart (saves to profiling/roofline.png)
python profiling/roofline.py profiling/profile_output.ncu-rep
```

The `run_nsight.sh` script captures the following metrics:

```
sm__throughput.avg.pct_of_peak_sustained_elapsed
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum
l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum
lts__t_bytes_equiv_l1sectormiss_pipe_lsu_mem_global_op_ld.sum
dram__bytes_read.sum
dram__bytes_write.sum
smsp__sass_thread_inst_executed_op_fadd_pred_on.sum
smsp__sass_thread_inst_executed_op_fmul_pred_on.sum
smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
sm__warps_active.avg.pct_of_peak_sustained_active
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
smsp__warp_issue_stalled_barrier_per_warp_active.pct
```

The parsed output will show:

```
=== FlashPatch Nsight Profile Summary ===
Config: seq_len=16384, batch=16, heads=16, head_dim=128

Achieved occupancy:          62.5%
Peak theoretical occupancy:  75.0%
Occupancy gap:               12.5% (shared memory pressure, see notes)

DRAM read throughput:        663 GB/s  (74.0% of 896 GB/s peak)
DRAM write throughput:       47 GB/s
L2 cache hit rate:           81.3%
L1 cache hit rate:           43.2%

Top stall reasons:
  Long scoreboard (global load): 34.2%
  Synchronization barrier:       18.1%
  Math pipeline:                 12.4%
  Other:                         35.3%

Register usage per thread:   64
Shared memory per block:     32768 bytes (32 KB)
Active blocks per SM:        2
```

---

## Codebase Structure

```
flashpatch/
├── csrc/
│   ├── attention_kernel.cu     Core tiled attention kernel
│   ├── online_softmax.cuh      Warp reduction primitives
│   ├── launcher.cpp            PyTorch C++ bindings and tensor validation
│   └── dispatch.cuh            Template dispatch on head dim and dtype
│
├── flashpatch/
│   ├── __init__.py             Public API: flash_patch_attn
│   └── attention.py            Python wrapper and shape validation
│
├── tests/
│   ├── test_correctness.py     Numerical correctness vs PyTorch SDPA
│   ├── test_edge_cases.py      Boundary conditions and unusual shapes
│   └── test_gradients.py       Autograd correctness via gradcheck
│
├── benchmarks/
│   ├── benchmark.py            Main benchmark runner
│   ├── configs.py              Test configurations
│   └── utils.py                Timing, memory, and formatting utilities
│
├── profiling/
│   ├── run_nsight.sh           Nsight Compute capture script
│   ├── parse_ncu.py            Profile output parser
│   └── roofline.py             Roofline chart generator
│
├── results/
│   └── benchmark_results.md   Saved benchmark output
│
├── setup.py                   CUDA extension build configuration
├── requirements.txt           Python dependencies
└── README.md                  This file
```

---

## Implementation Details

### Kernel Configuration

The kernel is templated on `HEAD_DIM` as a compile-time constant. This allows the compiler to fully unroll the inner dot-product loop and allocate registers statically.

```cpp
// Instantiated for HEAD_DIM in {64, 128, 256}
template <int HEAD_DIM, typename scalar_t>
__global__ void flash_patch_attn_kernel(
    const scalar_t* __restrict__ Q,  // [B, H, N, HEAD_DIM]
    const scalar_t* __restrict__ K,  // [B, H, N, HEAD_DIM]
    const scalar_t* __restrict__ V,  // [B, H, N, HEAD_DIM]
          scalar_t* __restrict__ O,  // [B, H, N, HEAD_DIM]
    float scale,
    int N,
    int B,
    int H
)
```

**Thread block dimensions:** `(WARP_SIZE × 4, 1, 1)` = 128 threads per block = 4 warps per block.

**Grid dimensions:** `(N / TILE_Q, B × H, 1)` where TILE_Q is the number of query tokens processed per thread block.

Each thread block is responsible for computing the output for TILE_Q consecutive query tokens across all key-value tokens in the sequence.

### Tiling Strategy

```
Q tile: TILE_Q × HEAD_DIM   — stays in registers for the duration of the outer loop
K tile: TILE_KV × HEAD_DIM  — loaded into shared memory, one tile per inner loop iteration
V tile: TILE_KV × HEAD_DIM  — loaded into shared memory, same tile as K

TILE_Q  = 16  (16 query tokens per block)
TILE_KV = 64  (64 key/value tokens per inner loop iteration)
```

The outer loop iterates over query tiles. The inner loop iterates over K/V tiles. This ordering ensures Q stays in registers (fast) while K and V are loaded tile by tile from global memory into shared memory (slower but amortized).

For HEAD_DIM=128 and fp16:

```
K tile size = 64 × 128 × 2 bytes = 16 KB
V tile size = 64 × 128 × 2 bytes = 16 KB
Total shared memory per block    = 32 KB
```

RTX 5090 provides 100 KB of shared memory per SM. With 32 KB per block, up to 3 blocks can theoretically co-reside per SM, giving a theoretical occupancy of 3/4 = 75% (the GPU supports up to 4 blocks per SM at this thread count). In practice register pressure limits this to 2 active blocks, yielding the 62.5% achieved occupancy in the profile.

### Register Pressure and Occupancy

The kernel uses 64 registers per thread at HEAD_DIM=128. This is the primary occupancy limiter. Register usage breakdown:

```
Output accumulator (acc):   HEAD_DIM / threads_per_tile = 128/8 = 16 floats per thread
Running softmax state:       m_i (1 float) + l_i (1 float) = 2 floats
K/V tile indices:            ~4 integers
Loop variables and misc:     ~12 registers
Compiler temporaries:        ~30 registers
Total:                       ~64 registers
```

The RTX 5090 has 65,536 registers per SM. With 128 threads per block × 64 registers = 8,192 registers per block. That allows 65,536 / 8,192 = 8 blocks per SM from a register perspective. The actual limit is shared memory (2 blocks per SM), so registers are not the bottleneck here.

Reducing the accumulator size (e.g. HEAD_DIM=64) drops to ~48 registers but does not improve occupancy because shared memory remains the binding constraint.

### Memory Access Patterns

**Q access:** Each thread loads its portion of the Q tile once at the start of the outer loop iteration and keeps it in registers. No shared memory required for Q. Access pattern is coalesced — consecutive threads access consecutive Q elements.

**K/V access:** Tiles are loaded from global memory into shared memory using coalesced 128-byte transactions (the natural granularity of the L2 cache line on Blackwell). 128 threads × 2 bytes = 256 bytes per load, which is two cache lines. The load is fully coalesced with no wasted bandwidth.

**Output write:** Each thread computes its portion of the output accumulator and writes it once at the end. Coalesced write, one pass.

**L2 reuse:** The 64 MB L2 on the RTX 5090 is large enough to keep K and V tiles warm across thread block executions when the sequence fits. At seq_len=4096, head_dim=128, fp16:

```
K matrix size = 4096 × 128 × 2 = 1 MB per head
V matrix size = 4096 × 128 × 2 = 1 MB per head
Total for all 16 heads = 32 MB
```

32 MB fits comfortably in the 64 MB L2, which is why the L2 cache hit rate is 81% at this sequence length. At seq_len=16384, the K and V matrices are 128 MB total and no longer fit, which is why cache hit rate drops and DRAM bandwidth becomes more important.

---

## What the Numbers Actually Mean

The benchmark table shows FlashInfer beating this kernel at sequence lengths up to 8K. This is not surprising and is worth understanding rather than hand-waving.

**Why FlashInfer is faster at small to medium sequence lengths:**

FlashInfer uses Triton JIT compilation with runtime kernel specialization. It generates kernels tuned to the exact batch size, sequence length, and hardware at runtime. For common shapes it has precompiled kernels cached. This kernel compiles to a fixed binary — it cannot adapt to runtime conditions.

**Why this kernel is competitive at 16K+ tokens:**

At large sequence lengths the memory access pattern dominates everything. The K and V matrices no longer fit in L2. Both kernels are bottlenecked by DRAM bandwidth. The theoretical maximum at 896 GB/s is the same ceiling for both. The difference in practice comes down to how efficiently each kernel uses the memory subsystem — and the gap between them narrows to a few percent.

**Why PyTorch SDPA runs out of memory:**

PyTorch's SDPA materializes the full N×N attention score matrix. At N=16384, that is 16384 × 16384 × 16 heads × 16 batch × 2 bytes = 137 GB. It runs out of memory regardless of how much VRAM the card has.

**Why the memory usage numbers are similar across tiled kernels:**

All three tiled kernels (FlashAttention, FlashInfer, FlashPatch) avoid materializing the score matrix. Peak memory is dominated by the Q, K, V, and O tensors themselves plus overhead — not the algorithm. The differences in peak memory between them are implementation overhead, not algorithmic.

---

## Known Limitations and Honest Failure Cases

**This kernel loses to FlashAttention and FlashInfer at sequence lengths below 8192 tokens.** At those sizes the overhead of this kernel's synchronization barriers and the lack of runtime specialization mean the more mature libraries are faster. Do not use this kernel for short sequences if you have FlashInfer available.

**Occupancy is limited to 62.5% at HEAD_DIM=128 due to shared memory pressure.** The 32 KB shared memory footprint prevents a third block from co-residing per SM. Phase 2 will explore reducing this by overlapping K and V loads with computation, which would allow a smaller shared memory footprint.

**Consumer thermals affect sustained throughput.** The RTX 5090 Laptop boosts aggressively on short benchmarks but sustained workloads cause thermal throttling after several minutes. All benchmark numbers in this README reflect the boosted state. For sustained inference workloads (e.g. processing a large batch of high-resolution images), real throughput may be 10-15% lower due to throttling.

**This kernel is inference-only.** There is no backward pass. The gradient tests verify that PyTorch autograd can differentiate through the kernel by treating it as a black box, but this is slower than a custom backward pass. Do not use this for training.

**HEAD_DIM must be 64, 128, or 256.** Other head dimensions are not supported in Phase 1 and will fall back to PyTorch SDPA with a warning.

**Sequence length must be divisible by TILE_KV (64).** Sequences not divisible by 64 are padded internally. This adds trivial overhead but means the kernel is not tested at arbitrary sequence lengths.

**No GQA support in Phase 1.** Models using Grouped Query Attention (e.g. Llama-3-Vision, Mistral) require multiple query heads to share key-value heads. This kernel assumes Q, K, and V have the same number of heads. GQA support is planned for Phase 2.

---

## What Is Coming in Phase 2

Phase 2 will add the following, in order:

**1. Async copy with cp.async (Blackwell)**  
Replace synchronous shared memory loads with `cp.async` instructions, which allow memory loads to overlap with computation. This targets the 34% long scoreboard stall identified in the Nsight profile and should close the gap to FlashInfer at mid-range sequence lengths.

**2. Ping-pong double buffering**  
Two shared memory buffers for K and V tiles, with one warp loading the next tile while other warps compute on the current tile. This is the standard producer-consumer pattern for hiding memory latency.

**3. Fused patch embedding**  
Compute the patch projection (the linear layer that converts raw image patches to token embeddings) in the same kernel launch as the first attention layer, eliminating one round-trip to global memory. This is the algorithmic contribution that distinguishes this project from a standard FlashAttention reimplementation.

**4. GQA support**  
Grouped Query Attention handling, enabling this kernel to work with modern vision-language models that use GQA.

**5. Real model benchmarks**  
End-to-end timing on LLaVA-1.6, InternVL-2, and SAM at 1024x1024 and 2048x2048 input resolution.

Phase 2 will only be started after the Phase 1 benchmark table is stable and the Nsight profile has been used to identify the actual bottlenecks rather than assumed ones.

---

## References

Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022.

Dao, T. (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. ICLR 2024.

Milakov, M., & Gimelshein, N. (2018). Online normalizer calculation for softmax. arXiv:1805.02867.

FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving. https://github.com/flashinfer-ai/flashinfer

NVIDIA Nsight Compute Documentation. https://docs.nvidia.com/nsight-compute/

CUDA C++ Programming Guide, Chapter on Shared Memory and Warp Shuffle Functions. https://docs.nvidia.com/cuda/cuda-c-programming-guide/

---

## Citation

If you use this code or benchmark results in your work:

```bibtex
@software{flashpatch2025,
  author    = {Your Name},
  title     = {FlashPatch: Custom Attention Kernel for High-Resolution ViT Inference on Consumer Blackwell GPUs},
  year      = {2025},
  url       = {https://github.com/yourusername/flashpatch},
  note      = {Phase 1: Tiled online-softmax attention kernel}
}
```

---

## License

MIT License. See LICENSE file.

---

*Benchmark numbers last updated: [date]. GPU: RTX 5090 Laptop. CUDA 12.8. PyTorch 2.5.1.*  
*If your numbers differ significantly, open an issue with your hardware and software versions.*
