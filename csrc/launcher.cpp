#include <torch/extension.h>

#include "dispatch.cuh"

namespace {

void check_tensor(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(),       name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.dim() == 4,      name, " must have shape [batch, heads, seq, head_dim]");
    TORCH_CHECK(
        x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
        name, " must be float16 or bfloat16");
}

}  // namespace

torch::Tensor flash_patch_attn_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    double scale,
    bool causal)
{
    check_tensor(q, "q");
    check_tensor(k, "k");
    check_tensor(v, "v");

    TORCH_CHECK(q.scalar_type() == k.scalar_type(), "q and k dtype mismatch");
    TORCH_CHECK(q.scalar_type() == v.scalar_type(), "q and v dtype mismatch");
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(0) == v.size(0), "batch size mismatch");
    TORCH_CHECK(q.size(1) == k.size(1) && q.size(1) == v.size(1), "head count mismatch");
    TORCH_CHECK(k.size(2) == v.size(2), "k and v sequence length mismatch");
    TORCH_CHECK(q.size(3) == k.size(3) && q.size(3) == v.size(3), "head dim mismatch");
    TORCH_CHECK(q.size(2) > 0, "q sequence length must be non-empty");
    TORCH_CHECK(k.size(2) > 0, "kv sequence length must be non-empty");
    TORCH_CHECK(
        q.size(3) == 32 || q.size(3) == 64 || q.size(3) == 128 || q.size(3) == 256,
        "head_dim must be 32, 64, 128, or 256, got ", q.size(3));

    // Reshape [B, H, N, D] → [B*H, N, D] for the kernel (keeps the same storage).
    const int B = q.size(0), H = q.size(1);
    auto q_bh = q.reshape({B * H, q.size(2), q.size(3)});
    auto k_bh = k.reshape({B * H, k.size(2), k.size(3)});
    auto v_bh = v.reshape({B * H, v.size(2), v.size(3)});

    // Allocate output with the same shape and dtype as q.
    auto out_bh = torch::empty_like(q_bh);

    flashpatch::dispatch_attention_forward(
        q_bh, k_bh, v_bh, out_bh,
        static_cast<float>(scale),
        causal);

    return out_bh.reshape({B, H, q.size(2), q.size(3)});
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &flash_patch_attn_forward,
          "FlashPatch attention forward (tiled online-softmax)",
          py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("scale"), py::arg("causal") = false);
}
