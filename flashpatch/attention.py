import math
from typing import Optional

import torch
import torch.nn.functional as F

try:
    from . import _C
except ImportError:  # pragma: no cover
    _C = None

_SUPPORTED_HEAD_DIMS = (32, 64, 128, 256)


def _check_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape [batch, heads, seq, head_dim]")
    # fp16/bf16 restriction applies to CUDA tensors (the kernel requirement).
    # CPU tensors fall back to reference SDPA which accepts any float dtype.
    if q.is_cuda and q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("flash_patch_attn supports float16 and bfloat16")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q, k, and v must have the same dtype")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")
    if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]:
        raise ValueError("q, k, and v must share batch and head dimensions")
    if k.shape[2] != v.shape[2]:
        raise ValueError("k and v must share sequence length")
    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("q, k, and v must share head_dim")
    if q.shape[2] == 0 or k.shape[2] == 0:
        raise ValueError("empty query or key/value sequences are not supported by the CUDA kernel")
    if q.shape[3] not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"head_dim must be one of {_SUPPORTED_HEAD_DIMS}, got {q.shape[3]}"
        )


def _reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    causal: bool = False,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=causal, scale=scale
    )


class _FlashPatchAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        causal: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, k, v)
        ctx.scale  = scale
        ctx.causal = causal
        if _C is None or not q.is_cuda:
            return _reference_attention(q, k, v, scale, causal)
        return _C.forward(
            q.contiguous(), k.contiguous(), v.contiguous(),
            float(scale), bool(causal)
        )

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v = ctx.saved_tensors
        with torch.enable_grad():
            q_ref = q.detach().requires_grad_(True)
            k_ref = k.detach().requires_grad_(True)
            v_ref = v.detach().requires_grad_(True)
            out   = _reference_attention(q_ref, k_ref, v_ref, ctx.scale, ctx.causal)
        grads = torch.autograd.grad(out, (q_ref, k_ref, v_ref), grad_out)
        # Return None for scale and causal (non-tensor inputs).
        return grads[0], grads[1], grads[2], None, None


def flash_patch_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[float] = None,
    causal: bool = False,
) -> torch.Tensor:
    """Tiled online-softmax attention.

    Drop-in replacement for F.scaled_dot_product_attention.
    Falls back to PyTorch SDPA if the CUDA extension is not built.

    Args:
        q, k, v: [batch, heads, seq, head_dim] fp16 or bf16 CUDA tensors.
        scale:   Attention scale factor (default: 1 / sqrt(head_dim)).
        causal:  If True, apply a causal (lower-triangular) mask.
    """
    _check_inputs(q, k, v)
    resolved_scale = (1.0 / math.sqrt(q.shape[-1])) if scale is None else float(scale)
    return _FlashPatchAttention.apply(q, k, v, resolved_scale, causal)
