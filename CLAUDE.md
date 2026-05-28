# FlashPatch — CLAUDE.md

## What this project is

A from-scratch CUDA attention kernel (Phase 1) targeting RTX 5090 Laptop (sm_120, Blackwell).
Phase 1 goal: correct tiled online-softmax attention, benchmarked honestly against PyTorch SDPA and FlashAttention v2.
No fusion, no pruning, no Blackwell-specific async paths — those are Phase 2.

## Build

```bash
pip install -e .          # compiles the CUDA extension (~3-5 min first time)
python -c "import flashpatch; print(flashpatch.__version__)"  # verify
```

**Requirements:** CUDA 12.8+, PyTorch 2.4+, Python 3.10+, GCC 11+.

Targets sm_86 (Ampere), sm_89 (Ada), sm_120 (Blackwell). If nvcc fails on sm_120, update CUDA toolkit to 12.8+.

## Test

Always run correctness tests before trusting any benchmark number.

```bash
python -m pytest tests/test_correctness.py -x -q   # fastest, run first
python -m pytest tests/test_edge_cases.py -q
python -m pytest tests/test_gradients.py -q         # slower (gradcheck)
python -m pytest tests/ -q                          # full suite
```

Tolerance is `atol=1e-2, rtol=1e-2` for fp16/bf16 — consistent with FlashAttention's own tests.
`test_gradients.py::test_gradcheck` runs in fp64 on CPU via the reference SDPA path.

## Benchmark

```bash
# Always use -m from the project root (relative imports require it)
python -m benchmarks.benchmark                        # full suite, saves results/benchmark_results.md
python -m benchmarks.benchmark --seq-len 4096         # single sequence length
python -m benchmarks.benchmark --mode memory          # peak memory only
python -m benchmarks.benchmark --mode both            # latency + memory
python -m benchmarks.benchmark --seq-len 1024 --batch 8 --heads 16 --head-dim 128
```

Install competitors for a complete table:
```bash
pip install flash-attn --no-build-isolation
```

## Codebase map

```
csrc/
  attention_kernel.cu   Core kernel — edit this for performance work
  online_softmax.cuh    Warp butterfly reductions (warp_reduce_sum, warp_reduce_max)
  dispatch.cuh          dtype × head_dim → kernel instantiation; also grid/block dims
  launcher.cpp          PyTorch C++ bindings, shape validation, reshape [B,H,N,D]→[B*H,N,D]

flashpatch/
  attention.py          Python API: flash_patch_attn(q, k, v, scale, causal)
                        Falls back to F.scaled_dot_product_attention if _C not built
  __init__.py           Public API + __version__

benchmarks/
  benchmark.py          Runner: latency + memory, multi-backend, CLI flags, saves MD
  configs.py            TOKEN_SIZES, HEAD_CONFIGS, BATCH_SIZES, DEFAULT_WARMUP/ITERS
  utils.py              median_ms, measure_memory_mb, format_table, maybe_import

tests/
  test_correctness.py   Full matrix (batch × seq × heads × head_dim × dtype × causal)
  test_edge_cases.py    Input validation + behavioural edge cases
  test_gradients.py     backward runs + gradcheck
```

## Kernel design (read before editing attention_kernel.cu)

**Thread layout:**
- Grid: `(ceil(q_len / 4), batch * heads)` — 4 warps per block
- Block: 128 threads (4 warps × 32 lanes)
- Each warp owns one Q token; all 4 warps share the K/V tile in shared memory

**Per-warp registers:**
- `q_reg[DPL]` — this warp's Q row (DPL = HEAD_DIM/32, e.g. 4 for HEAD_DIM=128)
- `acc[DPL]` — output accumulator
- `m_val`, `l_val` — online-softmax running max and denominator

**Shared memory:**
- K tile: `TILE_KV × HEAD_DIM × sizeof(scalar_t)` fp16/bf16
- V tile: same
- Total: `2 × TILE_KV × HEAD_DIM × 2` bytes, targeted at ~32 KB for all HEAD_DIM values
- `TILE_KV = 16384 / HEAD_DIM` (e.g. 64 for HEAD_DIM=128, 128 for HEAD_DIM=64)

**Tile loop invariant:**
Every thread in the block MUST reach both `__syncthreads()` calls each iteration — the one after loading and the one at the end. Never `break` or `continue` the outer tile loop inside a branch that only some threads take. Causal masking is handled with a `break` inside the inner j-loop only (no syncthreads there).

**Warp reductions:**
Use `warp_reduce_sum` from `online_softmax.cuh`. It uses `__shfl_xor_sync` (butterfly), which puts the result in EVERY lane. Do NOT switch to `__shfl_down_sync` — that only gives the result in lane 0 and would silently compute wrong output for all other lanes.

**Adding HEAD_DIM values:**
1. Add an instantiation in `attention_kernel.cu` (`INST(at::Half, D)` and `INST(at::BFloat16, D)`)
2. Add a `case D:` in `dispatch.cuh`
3. Add to `_check_inputs` in `attention.py` (`_SUPPORTED_HEAD_DIMS`)
4. Add TORCH_CHECK in `launcher.cpp`

## Phase 1 scope — do NOT add these

- No async copy (`cp.async`) — Phase 2
- No ping-pong double buffering — Phase 2
- No patch embedding fusion — Phase 2
- No GQA (grouped query attention) — Phase 2
- No token pruning — Phase 3
- No paged KV cache
- No tensor core (HMMA) paths
- Backward pass is reference SDPA only — no custom backward kernel

## Common pitfalls

**Sync divergence:** `__syncthreads()` must be reached by all threads unconditionally. Any control flow that would cause some threads to skip a syncthreads causes undefined behaviour. See "Tile loop invariant" above.

**`__shfl_down_sync` vs `__shfl_xor_sync`:** `__shfl_down_sync` puts the reduction result only in lane 0. Every warp lane needs the dot-product score to update its slice of the accumulator. Always use the butterfly (`__shfl_xor_sync`) variants in `online_softmax.cuh`.

**Shared memory dimensioning:** K and V each occupy `TILE_KV * HEAD_DIM * sizeof(scalar_t)` bytes. `shared_bytes` passed to `<<<grid, block, shared_bytes>>>` must equal `2 * TILE_KV * HEAD_DIM * sizeof(scalar_t)`. This is computed in `launch_attention_forward` from the template constants — do not hardcode it in `dispatch.cuh`.

**Reshape in launcher:** The C++ kernel treats Q/K/V as `[B*H, N, D]`. `launcher.cpp` reshapes `[B, H, N, D] → [B*H, N, D]` before calling `dispatch_attention_forward`, then reshapes the output back. `dispatch.cuh` uses `q.size(0)` for `batch_heads`, `q.size(1)` for `q_len`, `q.size(2)` for `head_dim` — not the 4D indexing.

**Tolerance:** fp16/bf16 accumulation drifts at long sequences. `atol=1e-2` is intentional. Do not tighten without switching the test to fp32.

**CPU fallback:** `flash_patch_attn` falls back to `F.scaled_dot_product_attention` when `_C` is not built or input is on CPU. This means tests pass without building the extension. Always build and verify with the CUDA kernel before benchmarking.

## Nsight profiling

```bash
bash profiling/run_nsight.sh              # captures to profiling/out/flashpatch.ncu-rep + CSV stdout
python profiling/parse_ncu.py <csv>       # parse metrics CSV
python profiling/roofline.py <csv>        # generate roofline scatter plot
```

Key metrics to watch after any kernel change:
- `sm__warps_active.avg.pct_of_peak_sustained_active` — occupancy
- `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` — memory stalls
- `lts__t_sectors_lookup_hit.pct` — L2 cache hit rate
- `dram__bytes_read.sum` — DRAM traffic (should be close to 2×kv_len×HEAD_DIM×sizeof(T) per Q token)
