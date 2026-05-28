"""
Edge-case and input-validation tests.
"""
import pytest
import torch

from flashpatch import flash_patch_attn


# ---------------------------------------------------------------------------
# Input validation (CPU tensors are fine for these — the kernel isn't reached)
# ---------------------------------------------------------------------------

def test_rejects_empty_query_sequence():
    q = torch.empty(1, 1, 0, 32, dtype=torch.float16)
    k = torch.empty(1, 1, 4, 32, dtype=torch.float16)
    v = torch.empty(1, 1, 4, 32, dtype=torch.float16)
    with pytest.raises(ValueError, match="empty"):
        flash_patch_attn(q, k, v)


def test_rejects_empty_kv_sequence():
    q = torch.empty(1, 1, 4, 32, dtype=torch.float16)
    k = torch.empty(1, 1, 0, 32, dtype=torch.float16)
    v = torch.empty(1, 1, 0, 32, dtype=torch.float16)
    with pytest.raises(ValueError, match="empty"):
        flash_patch_attn(q, k, v)


def test_rejects_unsupported_head_dim():
    q = torch.empty(1, 1, 4, 48, dtype=torch.float16)
    k = torch.empty(1, 1, 4, 48, dtype=torch.float16)
    v = torch.empty(1, 1, 4, 48, dtype=torch.float16)
    with pytest.raises(ValueError, match="head_dim"):
        flash_patch_attn(q, k, v)


def test_rejects_dtype_mismatch():
    q = torch.empty(1, 1, 4, 32, dtype=torch.float16)
    k = torch.empty(1, 1, 4, 32, dtype=torch.bfloat16)
    v = torch.empty(1, 1, 4, 32, dtype=torch.float16)
    with pytest.raises(TypeError, match="same dtype"):
        flash_patch_attn(q, k, v)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rejects_fp32_on_cuda():
    """fp32 is rejected only when targeting the CUDA kernel."""
    q = torch.empty(1, 1, 4, 32, device="cuda", dtype=torch.float32)
    k = torch.empty(1, 1, 4, 32, device="cuda", dtype=torch.float32)
    v = torch.empty(1, 1, 4, 32, device="cuda", dtype=torch.float32)
    with pytest.raises(TypeError):
        flash_patch_attn(q, k, v)


def test_rejects_3d_input():
    q = torch.empty(4, 32, dtype=torch.float16)
    k = torch.empty(4, 32, dtype=torch.float16)
    v = torch.empty(4, 32, dtype=torch.float16)
    with pytest.raises(ValueError):
        flash_patch_attn(q, k, v)


def test_rejects_batch_mismatch():
    q = torch.empty(2, 4, 8, 32, dtype=torch.float16)
    k = torch.empty(3, 4, 8, 32, dtype=torch.float16)
    v = torch.empty(3, 4, 8, 32, dtype=torch.float16)
    with pytest.raises(ValueError):
        flash_patch_attn(q, k, v)


def test_rejects_head_dim_mismatch():
    q = torch.empty(1, 4, 8, 64, dtype=torch.float16)
    k = torch.empty(1, 4, 8, 32, dtype=torch.float16)
    v = torch.empty(1, 4, 8, 32, dtype=torch.float16)
    with pytest.raises(ValueError):
        flash_patch_attn(q, k, v)


# ---------------------------------------------------------------------------
# Behavioural edge cases (CUDA required)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_single_kv_token():
    """With one KV token, output must equal that V vector (softmax([s]) = [1])."""
    import math
    q = torch.randn(1, 2, 4, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 2, 1, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 2, 1, 64, device="cuda", dtype=torch.float16)

    out = flash_patch_attn(q, k, v)
    # Expected: every query output = v[..., 0, :]
    expected = v.expand(-1, -1, q.shape[2], -1)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_causal_first_token_equals_v0():
    """Under causal masking, q[0] can only attend to k[0]/v[0], so out[0] = v[0]."""
    q = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.float16)

    out = flash_patch_attn(q, k, v, causal=True)
    # q[..., 0, :] sees only k[..., 0, :] → softmax([score_0]) = 1 → out = v[..., 0, :]
    torch.testing.assert_close(out[:, :, 0, :], v[:, :, 0, :], atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("seq_len", [33, 65, 100, 127])
def test_non_tile_multiple_seq_len(seq_len):
    """Sequences not divisible by TILE_KV are handled correctly via boundary masking."""
    import math
    import torch.nn.functional as F

    q = torch.randn(1, 4, seq_len, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 4, seq_len, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 4, seq_len, 64, device="cuda", dtype=torch.float16)
    scale = 1.0 / math.sqrt(64)

    expected = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=scale)
    actual   = flash_patch_attn(q, k, v)

    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_output_shape_preserved():
    q = torch.randn(3, 7, 64, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(3, 7, 48, 128, device="cuda", dtype=torch.float16)
    v = torch.randn(3, 7, 48, 128, device="cuda", dtype=torch.float16)
    out = flash_patch_attn(q, k, v)
    assert out.shape == q.shape
    assert out.dtype == q.dtype
    assert out.device == q.device
