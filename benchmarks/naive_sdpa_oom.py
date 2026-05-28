"""
Demonstrates the OOM that tiled attention avoids.

Forces PyTorch SDPA to use the naive math backend (full N×N matrix),
then compares against FlashPatch at increasing sequence lengths.

Run with:
    python -m benchmarks.naive_sdpa_oom
"""
import math
import sys
import torch
import torch.nn.functional as F
from flashpatch import flash_patch_attn

B, H, D = 16, 16, 128
DEVICE   = "cuda"
DTYPE    = torch.float16

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Config: batch={B} heads={H} head_dim={D} dtype=fp16\n")
print(f"{'seq_len':>8}  {'naive SDPA':>14}  {'FlashPatch':>12}")
print("-" * 42)

for seq in [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]:
    q = torch.randn(B, H, seq, D, device=DEVICE, dtype=DTYPE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    scale = 1.0 / math.sqrt(D)

    # Naive math backend: materialises the full N×N score matrix
    naive_result = "OOM"
    try:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=False, enable_math=True
        ):
            F.scaled_dot_product_attention(q, k, v, scale=scale)
        naive_result = "OK"
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()

    # FlashPatch: tiled, never materialises the score matrix
    fp_result = "OOM"
    try:
        flash_patch_attn(q, k, v)
        fp_result = "OK"
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()

    print(f"{seq:>8}  {naive_result:>14}  {fp_result:>12}")

    if naive_result == "OOM" and fp_result == "OOM":
        print("(both OOM — tensors themselves exceed VRAM at this batch size)")
        break
