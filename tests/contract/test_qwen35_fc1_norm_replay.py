"""Verify selective FC1 RMSNorm regeneration at TE's real autograd save boundary."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import fields
from datetime import timedelta
from functools import partial
from unittest.mock import patch

import pytest
import torch
from torch import nn


def _cpu_norm(x, _out, gamma, _bias, eps, _quantizer, dtype, normalization, _sm_margin, centered, *args, **kwargs):
    assert normalization == "RMSNorm"
    inv = torch.rsqrt(x.float().square().mean(dim=-1) + eps)
    y = x.float() * inv[:, None] * (gamma.float() + int(centered))
    return y.to(dtype), None, inv


def _cpu_gemm(a, b, *, layout="TN", **kwargs):
    if layout == "TN":
        out = b.float() @ a.float().T
    elif layout == "NT":
        out = b.float().T @ a.float()
    else:
        assert layout == "NN"
        out = b.float() @ a.float()
    return out.to(b.dtype), None, None, None


def _cpu_forward_impl(args):
    from transformer_engine.pytorch.module import layernorm_linear as te

    x = args.inp.reshape(-1, args.inp.shape[-1])
    z, mu, rsigma = te.apply_normalization(
        x, None, args.ln_weight, None, args.eps, None, x.dtype, args.normalization,
        args.fwd_ln_sm_margin, args.zero_centered_gamma,
    )
    y = te.general_gemm(args.weight, z, layout="TN")[0]
    # Same alias map as BF16 TP1: setup_ctx recovers gamma and both weight
    # slots from the autograd inputs. The normalized activation has its own storage.
    aliases = (None, "weight", "weight", None, "ln_weight", None, None, None)
    state = {"fsdp_shapes": [], "saved_tensor_aliases": aliases,
             "is_weight_param_quantized": False, "ln_out_needs_gather": False}
    return y.reshape(*args.inp.shape[:-1], -1), None, None, (x, None, None, None, None, z, mu, rsigma), state


def _cpu_backward_impl(args):
    from transformer_engine.pytorch.module import layernorm_linear as te

    dy = args.grad_output.reshape(-1, args.grad_output.shape[-1])
    dw = te.general_gemm(args.ln_out, dy, grad=True, layout="NT")[0]
    dz = te.general_gemm(args.saved_weight, dy, grad=True, layout="NN")[0].float()
    xhat = args.inputmat.float() * args.rsigma[:, None]
    gamma = args.ln_weight.float() + int(args.zero_centered_gamma)
    dxhat = dz * gamma
    dx = (dxhat - xhat * (xhat * dxhat).mean(-1, keepdim=True)) * args.rsigma[:, None]
    return dx.to(dy.dtype).view(args.inp_shape), (dz * xhat).sum(0).to(dy.dtype), None, dw, None


def _cpu_forward(module, x):
    from transformer_engine.pytorch.module import layernorm_linear as te

    args = dict.fromkeys(field.name for field in fields(te.LayerNormLinearFwdArgs))
    args.update(
        inp=x, ln_weight=module.layer_norm_weight, weight=module.weight,
        input_requires_grad=True, ln_weight_requires_grad=True, weight_requires_grad=True,
        eps=module.eps, normalization="RMSNorm", zero_centered_gamma=module.zero_centered_gamma,
        activation_dtype=x.dtype, fwd_ln_sm_margin=module.fwd_ln_sm_margin, bwd_ln_sm_margin=0,
        parallel_mode="column", tp_size=1, is_grad_enabled=True, fp8=False, debug=False,
        sequence_parallel=False, return_layernorm_output=False, return_layernorm_output_gathered=False,
        fuse_wgrad_accumulation=False, is_fsdp2=True, cpu_offloading=False,
    )
    y, _, _ = te._LayerNormLinear.apply(x, module.layer_norm_weight, None, module.weight, None,
                                        te.LayerNormLinearFwdArgs(**args))
    return y, None


def _make_projection(device):
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear as FC1

    if device == "cpu":
        # Keep the TE class and its real _LayerNormLinear autograd Function,
        # setup_ctx, save/restore, and backward dispatch. Replace CUDA kernels.
        mod = FC1.__new__(FC1)
        nn.Module.__init__(mod)
        mod.register_parameter("weight", nn.Parameter(torch.randn(192, 64, dtype=torch.bfloat16) * 0.1))
        mod.register_parameter("layer_norm_weight", nn.Parameter(torch.rand(64, dtype=torch.bfloat16) + 0.25))
        mod.normalization = "RMSNorm"
        mod.eps = 1e-6
        mod.zero_centered_gamma = False
        mod.tp_size = 1
        mod.use_bias = False
        mod.fwd_ln_sm_margin = 0
        mod.forward = partial(_cpu_forward, mod)
        return mod

    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig

    cfg = TransformerConfig(
        num_layers=64, hidden_size=64, num_attention_heads=4, normalization="RMSNorm",
        bf16=True, params_dtype=torch.bfloat16, gradient_accumulation_fusion=False,
    )
    return FC1(64, 192, config=cfg, init_method=partial(nn.init.normal_, std=0.03),
               gather_output=False, bias=False, skip_bias_add=False, is_expert=False,
               pg_collection=ProcessGroupCollection(tp=torch.distributed.group.WORLD))


class _Layer(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = _make_projection(device)

    def forward(self, x):
        return self.mlp.linear_fc1(x)[0]


def _compare(device, mesh=None):
    from transformer_engine.pytorch.module import layernorm_linear as te
    from qwen_sft.megatron.ffn_norm_replay import configure_retained_ffn_norm, ffn_norm_replay

    def run(enabled):
        torch.manual_seed(507)
        selected, control, second = (_Layer(device) for _ in range(3))
        initial = torch.Generator(device=device).manual_seed(676)
        with torch.no_grad():
            for layer in (selected, control, second):
                fc1 = layer.mlp.linear_fc1
                fc1.weight.normal_(0, 0.1, generator=initial)
                fc1.layer_norm_weight.uniform_(0.25, 1.25, generator=initial)
        # Different configurations also have to survive resharding and
        # reverse-order backward. Both the ordinary and centered affine apply.
        second.mlp.linear_fc1.eps = 0.125
        second.mlp.linear_fc1.zero_centered_gamma = True
        second.mlp.linear_fc1.fwd_ln_sm_margin = 1
        if enabled:
            configure_retained_ffn_norm([selected, second])
        if mesh is not None:
            from torch.distributed.fsdp import fully_shard

            for layer in (selected, control, second):
                fully_shard(layer, mesh=mesh, reshard_after_forward=True)
        g = torch.Generator(device=device).manual_seed(912 + torch.distributed.get_rank())
        sizes = (32, 48, 64, 80)
        xs = [torch.randn(s, 1, 64, device=device, dtype=torch.bfloat16, generator=g).requires_grad_()
              for s in sizes]
        records, norm_refs, calls, saved_sizes = [], [], [], []
        with ExitStack() as stack:
            norm = _cpu_norm if device == "cpu" else te.apply_normalization
            gemm = _cpu_gemm if device == "cpu" else te.general_gemm

            def counted_norm(*args, **kwargs):
                out = norm(*args, **kwargs)
                norm_refs.append((args[0].shape[0], args[4], args[8], args[9], out[0].detach().float().sum().item()))
                return out

            def counted_gemm(*args, **kwargs):
                calls.append((kwargs.get("grad", False), kwargs.get("layout", "TN")))
                return gemm(*args, **kwargs)

            stack.enter_context(patch.object(te, "apply_normalization", counted_norm))
            stack.enter_context(patch.object(te, "general_gemm", counted_gemm))
            if device == "cpu":
                stack.enter_context(patch.object(te, "_layernorm_linear_forward_impl", _cpu_forward_impl))
                stack.enter_context(patch.object(te, "_layernorm_linear_backward_impl", _cpu_backward_impl))
            if enabled:
                stack.enter_context(ffn_norm_replay())
            ys = []
            for layer, x in zip((selected, control, second, selected), xs, strict=True):
                saved = []

                def pack(t):
                    saved.append((t.numel(), t.dtype))
                    return t.detach()

                with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                    ys.append(layer(x))
                saved_sizes.append(saved.count((x.numel(), x.dtype)))
            for y in reversed(ys):
                dy = torch.randn(y.shape, device=device, dtype=y.dtype, generator=g)
                y.backward(dy)
            records.extend(y.detach().clone() for y in ys)
            records.extend(x.grad.clone() for x in xs)
            for layer in (selected, control, second):
                for p in layer.parameters():
                    grad = p.grad.to_local() if mesh is not None else p.grad
                    records.append(grad.clone())
        return records, saved_sizes, calls, norm_refs

    ref, reference_sizes, reference_gemms, reference_norms = run(False)
    trial, trial_sizes, trial_gemms, trial_norms = run(True)
    assert [r - c for r, c in zip(reference_sizes, trial_sizes, strict=True)] == [1, 0, 1, 1]
    assert Counter(trial_gemms) == Counter(reference_gemms) == {(False, "TN"): 4, (True, "NN"): 4, (True, "NT"): 4}
    # Overlapping forwards through two selected modules rebuild the correct
    # inputs and gamma in reverse order, leaving the intervening control alone.
    assert trial_norms == reference_norms + [reference_norms[i] for i in (3, 2, 0)]
    for val, expected in zip(trial, ref, strict=True):
        torch.testing.assert_close(val, expected, atol=0, rtol=0)


def _gloo_worker(rank, rendezvous):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        _compare("cpu", DeviceMesh.from_group(dist.group.WORLD, "cpu"))
    finally:
        dist.destroy_process_group()


def test_sharded_fc1_norm_storage_and_gradients_on_cpu(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Native CPU FSDP2 requires Gloo")
    torch.multiprocessing.spawn(_gloo_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned TE on a GPU")
def test_native_fc1_norm_storage_and_gradients_on_cuda(tmp_path):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), world_size=1, rank=0)
    try:
        _compare("cuda")
    finally:
        dist.destroy_process_group()
