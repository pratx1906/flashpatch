"""
Numerical correctness tests: FlashPatch vs PyTorch SDPA (ground truth).

Covers the full matrix described in the README:
  batch sizes:       1, 4, 16
  sequence lengths:  64, 196, 512, 1024, 2048
  head dims:         32, 64, 128
  num heads:         8, 12, 16
  dtypes:            fp16, bf16
  causal:            False, True

Tolerances are 1e-2 (atol + rtol), consistent with FlashAttention's own tests
for reduced-precision arithmetic.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from flashpatch import flash_patch_attn

ATOL = 1e-2
RTOL = 1e-2


def ref_attn(q, k, v, causal):
    scale = 1.0 / math.sqrt(q.shape[-1])
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=causal, scale=scale
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch",    [1, 4, 16])
@pytest.mark.parametrize("seq_len",  [64, 196, 512, 1024, 2048])
@pytest.mark.parametrize("heads",    [8, 12, 16])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("dtype",    [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal",   [False, True])
def test_matches_sdpa(batch, seq_len, heads, head_dim, dtype, causal):
    torch.manual_seed(42)
    q = torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=dtype)

    expected = ref_attn(q, k, v, causal)
    actual   = flash_patch_attn(q, k, v, causal=causal)

    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cross_attention_different_seq_lens(dtype):
    """q_len != kv_len (encoder-decoder / cross-attention)."""
    torch.manual_seed(0)
    q = torch.randn(2, 8, 17, 64, device="cuda", dtype=dtype)
    k = torch.randn(2, 8, 37, 64, device="cuda", dtype=dtype)
    v = torch.randn(2, 8, 37, 64, device="cuda", dtype=dtype)

    expected = ref_attn(q, k, v, causal=False)
    actual   = flash_patch_attn(q, k, v)

    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_batch_1_single_head(head_dim):
    """Minimal case: single batch, single head."""
    torch.manual_seed(1)
    q = torch.randn(1, 1, 32, head_dim, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 1, 32, head_dim, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 1, 32, head_dim, device="cuda", dtype=torch.float16)

    expected = ref_attn(q, k, v, causal=False)
    actual   = flash_patch_attn(q, k, v)

    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_explicit_scale():
    """Custom scale factor is forwarded correctly."""
    q = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    scale = 0.1

    expected = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=scale)
    actual   = flash_patch_attn(q, k, v, scale=scale)

    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
