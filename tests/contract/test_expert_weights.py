import pytest


def test_packing_preserves_expert_outputs_gradients_and_optimizer_update():
    torch = pytest.importorskip("torch")
    from qwen_sft.megatron.expert_weights import pack_expert_linear

    class ExpertLinear(torch.nn.Module):
        num_gemms = 4
        single_grouped_weight = use_bias = fuse_wgrad_accumulation = (
            delay_wgrad_compute
        ) = False
        use_grouped_tensor = True

        def __init__(self):
            super().__init__()
            for i in range(self.num_gemms):
                weight = torch.nn.Parameter(torch.randn(7, 5, dtype=torch.bfloat16))
                weight.allreduce = False
                weight.partition_dim = 0
                self.register_parameter(f"weight{i}", weight)

        def _get_weight_tensors(self):
            return [getattr(self, f"weight{i}") for i in range(self.num_gemms)]

        def forward(self, inputs):
            return [
                x @ w.T for x, w in zip(inputs, self._get_weight_tensors(), strict=True)
            ]

    torch.manual_seed(17)
    original = ExpertLinear()
    packed = ExpertLinear()
    packed.load_state_dict(original.state_dict())
    pack_expert_linear(packed)
    assert len(list(packed.parameters())) == 1
    assert packed.packed_weight.allreduce is False
    assert packed.packed_weight.partition_dim == 1
    assert sum(p.numel() for p in packed.parameters()) == sum(
        p.numel() for p in original.parameters()
    )
    inputs = [torch.randn(n, 5, dtype=torch.bfloat16) for n in (3, 5, 0, 11)]
    outputs = original(inputs)
    actual = packed(inputs)
    for a, b in zip(actual, outputs, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    grads = [torch.randn_like(y) for y in outputs]
    torch.autograd.backward(outputs, grads)
    torch.autograd.backward(actual, grads)
    torch.testing.assert_close(
        packed.packed_weight.grad,
        torch.stack([p.grad for p in original.parameters()]),
        atol=0,
        rtol=0,
    )
    for model in (original, packed):
        torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False).step()
    torch.testing.assert_close(
        packed.packed_weight, torch.stack(list(original.parameters())), atol=0, rtol=0
    )
    with pytest.raises(ValueError, match="already packed"):
        pack_expert_linear(packed)
