# FlashPatch Benchmark Results

**GPU:     NVIDIA GeForce RTX 5090 Laptop GPU**  
**CUDA:    12.8**  
**PyTorch: 2.11.0+cu128**  
**Started: 2026-05-28 06:25:55**  
**Mode:    memory  warmup=25  iters=100**  

## Memory

| backend    | batch | seq   | peak_memory_mb |
| ---------- | ----- | ----- | -------------- |
| flashpatch | 16    | 196   | 49             |
| sdpa       | 16    | 196   | 49             |
| flashpatch | 16    | 512   | 128            |
| sdpa       | 16    | 512   | 128            |
| flashpatch | 16    | 1024  | 256            |
| sdpa       | 16    | 1024  | 256            |
| flashpatch | 16    | 4096  | 1024           |
| sdpa       | 16    | 4096  | 1024           |
| flashpatch | 16    | 16384 | 4096           |
| sdpa       | 16    | 16384 | 4096           |
| flashpatch | 16    | 65536 | 16384          |
| sdpa       | 16    | 65536 | 16384          |

