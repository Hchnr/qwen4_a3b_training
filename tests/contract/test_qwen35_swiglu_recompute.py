from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn


def _run_pair(reference, trial, inputs):
    """Check storage lifetime and compare two outstanding microbatches plus all gradients."""
    snapshots, up_outputs = [], []
    calls = {"fc1": 0, "fc2": 0}
    width = trial.linear_fc2.weight.shape[-1]

    def capture_gate(module, args):
        gate, = args
        snapshots.append((gate.detach(), gate.detach().clone()))
        assert gate.is_contiguous() and gate.shape[-1] == width
        calls["fc2"] += 1

    def capture_fc1(module, args, output):
        calls["fc1"] += 1
        up_outputs.append(output[0].detach())

    trial.linear_fc2.register_forward_pre_hook(capture_gate)
    trial.linear_fc1.register_forward_hook(capture_fc1)
    ref_x = [x.detach().clone().requires_grad_() for x in inputs]
    trial_x = [x.detach().clone().requires_grad_() for x in inputs]
    ref_outputs = [reference(x, padding_mask=None)[0] for x in ref_x]
    ys = [trial(x, padding_mask=None)[0] for x in trial_x]
    for idx, (y, ref) in enumerate(zip(ys, ref_outputs, strict=True)):
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        released, saved = snapshots[idx]
        assert released.untyped_storage().nbytes() == 0
        assert up_outputs[idx].untyped_storage().nbytes() == 2 * saved.numel() * saved.element_size()
    for idx in (1, 0):
        grad = torch.randn_like(ys[idx])
        ref_outputs[idx].backward(grad)
        ys[idx].backward(grad)
        released, saved = snapshots[idx]
        assert released.untyped_storage().nbytes() == saved.numel() * saved.element_size()
        torch.testing.assert_close(released, saved, rtol=0, atol=0)
        torch.testing.assert_close(trial_x[idx].grad, ref_x[idx].grad, rtol=0, atol=0)
    assert calls == {"fc1": len(inputs), "fc2": len(inputs)}
    for p, ref in zip(trial.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref.grad, rtol=0, atol=0)


def test_pinned_checkpoint_releases_only_swiglu_output(monkeypatch):
    from megatron.core.tensor_parallel import random as tp_random
    from megatron.core.transformer.mlp import MLP
    from qwen_sft.megatron.swiglu_recompute import _retained_swiglu_forward

    # CPU substitution only for Megatron's CUDA RNG state helpers. Both
    # native checkpoint autograd and its C++ StorageImpl rebuild are exercised.
    monkeypatch.setattr(tp_random, "_get_recompute_rng_states", lambda: (None, ()))
    monkeypatch.setattr(tp_random, "_replay_rng_states", lambda *args: nullcontext())

    class Project(nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    class DenseFFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                use_te_activation_func=False, bias_activation_fusion=True, gated_linear_unit=True,
                activation_func_fp8_input_store=False, cpu_offloading=False, activation_func_clamp_value=None,
                activation_func_tanh_clamp_scale=None, activation_func_tanh_clamp_scale_linear=None,
            )
            self.activation_func = torch.nn.functional.silu
            self.linear_fc1 = Project(16, 96, bias=False)
            self.linear_fc2 = Project(48, 16, bias=False)

        forward = MLP.forward

    torch.manual_seed(30)
    ref = DenseFFN().bfloat16()
    trial = deepcopy(ref)
    trial.forward = partial(_retained_swiglu_forward, trial)
    inputs = [torch.randn(64, 1, 16, dtype=torch.bfloat16) for _ in range(2)]
    _run_pair(ref, trial, inputs)


@pytest.mark.parametrize("device", ["meta", "cuda"])
def test_pinned_te_mlp_configuration_and_gradients(device, tmp_path, monkeypatch):
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear, TERowParallelLinear
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.mlp import MLP, MLPSubmodules
    from megatron.core.transformer.transformer_config import TransformerConfig
    from qwen_sft.megatron.swiglu_recompute import configure_retained_swiglu

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Native TE BF16 kernels require CUDA")
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    try:
        group = ProcessGroupCollection(tp=dist.group.WORLD)
        cfg = TransformerConfig(
            hidden_size=128, num_attention_heads=4, num_layers=64, ffn_hidden_size=384, bf16=True,
            gated_linear_unit=True, activation_func=torch.nn.functional.silu, bias_activation_fusion=True,
            add_bias_linear=False, normalization="RMSNorm", params_dtype=torch.bfloat16,
            init_model_with_meta_device=device == "meta", perform_initialization=device != "meta",
        )
        spec = MLPSubmodules(linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear)
        def make():
            return MLP(cfg, spec, ffn_hidden_size=384, tp_group=group.tp, pg_collection=group)

        if device == "meta":
            # Only the TE constructors require this guard for metadata-only weights.
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        trial = make()
        configure_retained_swiglu([SimpleNamespace(mlp=trial)])
        if device == "cuda":
            ref = make()
            ref.load_state_dict(trial.state_dict())
            inputs = [torch.randn(128, 1, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
            _run_pair(ref, trial, inputs)
        else:
            assert all(p.device.type == "meta" for p in trial.parameters())
            cfg.add_bias_linear = True
            with pytest.raises(ValueError, match="bias-free"):
                configure_retained_swiglu([SimpleNamespace(mlp=trial)])
    finally:
        dist.destroy_process_group()
