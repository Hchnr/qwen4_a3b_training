"""Check cache scope and the pinned TE BF16 autograd path for GDN input GEMM."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.fc2_replay import _scoped_checkpoint
from qwen_sft.megatron.gdn_input_replay import _gemm, _projection_forward, configure_gdn_input_replay


def run_two_packs(module, inputs, *, scoped):
    module.zero_grad(set_to_none=True)
    for x in inputs:
        x.grad = None
    check = partial(checkpoint, use_reentrant=True)

    def block(x):
        y = module(x)
        if isinstance(y, tuple):
            y = y[0]
        return y.tanh()

    outputs = [_scoped_checkpoint(check, block, x) if scoped else check(block, x) for x in inputs]
    # Both checkpoint forwards are live before backward visits either one.
    for y in outputs:
        y.float().square().sum().backward()
    grads = [v.grad.clone() for v in (*inputs, *module.parameters()) if v.requires_grad]
    return [*(o.detach().clone() for o in outputs), *grads]


@pytest.mark.parametrize("packed_axis", [False, True])
def test_replay_cache_lifetime_and_gradient_on_cpu(packed_axis):
    # The test Function parallels TE's no-grad forward and native dgrad/wgrad.
    calls = []
    def native(w, x, **kwargs):
        calls.append(1)
        return x @ w.T, None, None, None

    class Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return _gemm(native, w, x, out_dtype=w.dtype)[0]
        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            return dy @ w, dy.reshape(-1, dy.shape[-1]).T @ x.reshape(-1, x.shape[-1])

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
            self.weight = torch.nn.Parameter(torch.randn(32, 16, dtype=torch.bfloat16))
        def forward(self, x):
            return Linear.apply(self.norm(x), self.weight)

    torch.manual_seed(27)
    layer = Layer()
    shape = (1, 16) if packed_axis else (16,)
    inputs = [torch.randn(n, *shape, dtype=torch.bfloat16).requires_grad_() for n in (17, 23)]
    ref = run_two_packs(layer, inputs, scoped=False)
    assert len(calls) == 4
    calls.clear()
    layer.forward = partial(_projection_forward, layer, layer.forward)
    actual = run_two_packs(layer, inputs, scoped=True)
    assert len(calls) == 2
    for a, b in zip(actual, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_checkpoint_installs_and_restores_pinned_te_dispatcher(monkeypatch):
    pytest.importorskip("megatron.core.activation_policy.recompute.recompute")
    from megatron.core.activation_policy.recompute import recompute
    from transformer_engine.pytorch.module import layernorm_linear
    from qwen_sft.megatron.gdn_input_replay import gdn_input_checkpoint_cache

    # Exercise both patches used in pretrain and check a second backward through
    # the same checkpoint after its cached storage has been released.
    native = lambda w, x, **kwargs: (x @ w.T, None, None, None)
    monkeypatch.setattr(layernorm_linear, "general_gemm", native)
    cpu_checkpoint = partial(checkpoint, use_reentrant=True)
    monkeypatch.setattr(recompute, "precision_aware_checkpoint", cpu_checkpoint)
    w = torch.randn(8, 4, dtype=torch.bfloat16, requires_grad=True)
    x = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
    counts = []

    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp, weight):
            ctx.save_for_backward(inp, weight)
            return layernorm_linear.general_gemm(weight, inp, out_dtype=inp.dtype)[0]
        @staticmethod
        def backward(ctx, dy):
            inp, weight = ctx.saved_tensors
            counts.append(1)
            return dy @ weight, dy.T @ inp

    module = torch.nn.Module()
    project = partial(_projection_forward, module, lambda inp: Projection.apply(inp, w))
    with gdn_input_checkpoint_cache():
        y = recompute.precision_aware_checkpoint(project, x)
        y.sum().backward(retain_graph=True)
        reference = x.grad.clone(), w.grad.clone()
        x.grad = w.grad = None
        y.sum().backward()
    assert len(counts) == 2
    torch.testing.assert_close(x.grad, reference[0], rtol=0, atol=0)
    torch.testing.assert_close(w.grad, reference[1], rtol=0, atol=0)
    assert recompute.precision_aware_checkpoint is cpu_checkpoint
    assert layernorm_linear.general_gemm is native


def make_projection(device, *, in_dim=4096, out_dim=12352):
    pytest.importorskip("megatron.core.extensions.transformer_engine")
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.process_groups_config import ProcessGroupCollection

    config = TransformerConfig(num_layers=64, hidden_size=in_dim, num_attention_heads=8,
                               normalization="RMSNorm", bf16=True, params_dtype=torch.bfloat16,
                               init_model_with_meta_device=device=="meta", perform_initialization=device!="meta",
                               gradient_accumulation_fusion=False)
    return TELayerNormColumnParallelLinear(
        in_dim, out_dim, config=config, init_method=partial(torch.nn.init.normal_, std=0.02),
        gather_output=False, bias=False, skip_bias_add=False, is_expert=False,
        pg_collection=ProcessGroupCollection(),
    )


def test_selected_native_gdn_modules_on_meta(monkeypatch):
    pytest.importorskip("megatron.core.ssm.gated_delta_net.gdn")
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(64))
    for i in (2, 4):
        mixer = GatedDeltaNet.__new__(GatedDeltaNet)
        torch.nn.Module.__init__(mixer)
        layers[i].self_attention = mixer
        mixer.in_proj = make_projection("meta")
    models = [SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers)))]
    configure_gdn_input_replay(models, positions=(4,))
    assert layers[4].self_attention.in_proj.forward.func is _projection_forward
    assert not isinstance(layers[2].self_attention.in_proj.forward, partial)
    with pytest.raises(ValueError, match="GatedDeltaNet"):
        configure_gdn_input_replay(models, positions=(6,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned TE on a GPU")
def test_native_te_gdn_input_gemm_and_all_gradients_on_cuda():
    from transformer_engine.pytorch.module import layernorm_linear
    torch.manual_seed(712)
    # Real model channels; shorten the token axis to limit preflight memory.
    layer = make_projection("cuda")
    inputs = [torch.randn(n, 1, 4096, device="cuda", dtype=torch.bfloat16).requires_grad_() for n in (128, 192)]
    native = layernorm_linear.general_gemm
    calls = []
    def counted(*args, **kwargs):
        calls.append((kwargs.get("grad", False), kwargs.get("layout", "TN")))
        return native(*args, **kwargs)

    with patch.object(layernorm_linear, "general_gemm", counted):
        ref = run_two_packs(layer, inputs, scoped=False)
    before = list(calls)
    calls.clear()
    layer.forward = partial(_projection_forward, layer, layer.forward)
    with patch.object(layernorm_linear, "general_gemm", partial(_gemm, counted)):
        actual = run_two_packs(layer, inputs, scoped=True)
    assert before.count((False, "TN")) == 4 and calls.count((False, "TN")) == 2
    assert [c for c in before if c[0]] == [c for c in calls if c[0]]
    assert any(k == "NN" for _, k in calls) and any(k == "NT" for _, k in calls)
    for a, b in zip(actual, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
