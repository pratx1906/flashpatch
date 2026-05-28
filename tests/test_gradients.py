"""
Gradient correctness tests.

test_backward_runs:   Verifies that .backward() executes without error and
                      produces non-None gradients for all inputs.

test_gradcheck:       Uses torch.autograd.gradcheck with finite differences to
                      verify the backward pass is numerically correct.
                      Runs in fp64 via the reference SDPA path (no CUDA kernel)
                      so the tolerance is tight.
"""
import pytest
import torch
from torch.autograd import gradcheck

from flashpatch import flash_patch_attn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_backward_runs(dtype, causal):
    q = torch.randn(1, 2, 8, 32, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(1, 2, 8, 32, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(1, 2, 8, 32, device="cuda", dtype=dtype, requires_grad=True)

    out  = flash_patch_attn(q, k, v, causal=causal)
    loss = out.float().square().mean()
    loss.backward()

    assert q.grad is not None
    assert k.grad is not None
    assert v.grad is not None
    assert q.grad.shape == q.shape
    assert k.grad.shape == k.shape
    assert v.grad.shape == v.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("causal", [False, True])
def test_gradcheck(causal):
    """
    gradcheck runs finite-difference comparisons. We use fp64 on CPU so the
    forward path hits the reference SDPA implementation — this verifies that
    the backward formula is analytically correct, independent of the CUDA kernel.
    """
    torch.manual_seed(7)
    # Small tensors: gradcheck is O(n) forward passes.
    q = torch.randn(1, 2, 4, 32, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 2, 4, 32, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 2, 4, 32, dtype=torch.float64, requires_grad=True)

    def fn(q, k, v):
        return flash_patch_attn(q, k, v, causal=causal)

    assert gradcheck(fn, (q, k, v), eps=1e-5, atol=1e-4, rtol=1e-3)
