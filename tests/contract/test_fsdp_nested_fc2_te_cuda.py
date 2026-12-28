"""Explicit 2-H100 native TE/FSDP2 numerical gate; launch with torchrun.

QWEN35_FC2_TE_CUDA_GATE=1 python -m torch.distributed.run --standalone \\
    --nproc-per-node=2 -m pytest -q -s tests/contract/test_fsdp_nested_fc2_te_cuda.py
"""
import os
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.megatron.fsdp_fc2 import shard_fc2_before_parent
from qwen_sft.megatron.fsdp_single_all_gather import single_parameter_all_gather


def _assert_equivalent(actual, expected, *, exact):
    # Separate groups may cause NCCL to choose a different reduction schedule.
    # The same nested groups must be identical with and without direct receive.
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0 if exact else 1e-2,
                               atol=0 if exact else 3e-3, check_dtype=True)


class _NativeLayer(nn.Module):
    def __init__(self, cfg, tp):
        super().__init__()
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear, TERowParallelLinear
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.transformer.mlp import MLP, MLPSubmodules
        from qwen_sft.megatron.swiglu_recompute import configure_retained_swiglu
        from qwen_sft.megatron.ffn_norm_replay import configure_retained_ffn_norm

        pg = ProcessGroupCollection(tp=tp)
        spec = MLPSubmodules(linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear)
        self.mlp = MLP(cfg, spec, ffn_hidden_size=12288, tp_group=tp, pg_collection=pg)
        configure_retained_swiglu([self])
        configure_retained_ffn_norm([self])

    def forward(self, x):
        result, bias = self.mlp(x, padding_mask=None)
        if bias is not None:
            raise RuntimeError("Expected the native bias-free FC2")
        return x + result


class _NativeModel(nn.Module):
    def __init__(self, cfg, tp):
        super().__init__()
        self.layers = nn.ModuleList([_NativeLayer(cfg, tp)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.skipif(os.environ.get("QWEN35_FC2_TE_CUDA_GATE") != "1", reason="explicit two-rank CUDA gate")
def test_real_te_fc2_direct_gather_with_recomputed_swiglu():
    from megatron.core.transformer.transformer_config import TransformerConfig
    from qwen_sft.megatron.ffn_norm_replay import ffn_norm_replay

    assert torch.__version__.startswith("2.12.0a0+0291f960b6")
    assert os.environ.get("WORLD_SIZE") == "2", "Launch exactly two ranks with torchrun"
    assert torch.cuda.is_available(), "CUDA is required when the explicit gate is enabled"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    assert torch.cuda.get_device_capability(device) == (9, 0), "The gate requires two H100 GPUs"
    dist.init_process_group("nccl")
    try:
        rank = dist.get_rank()
        # TE tensor parallel is local; FSDP shards the same two-rank DP mesh.
        singleton_groups = [dist.new_group([i]) for i in range(2)]
        tp = singleton_groups[rank]
        mesh = init_device_mesh("cuda", (2,))
        cfg = TransformerConfig(
            hidden_size=4096, num_attention_heads=16, num_layers=64, ffn_hidden_size=12288,
            bf16=True, params_dtype=torch.bfloat16, gated_linear_unit=True,
            activation_func=torch.nn.functional.silu, bias_activation_fusion=True,
            add_bias_linear=False, normalization="RMSNorm", layernorm_zero_centered_gamma=True,
            gradient_accumulation_fusion=False, perform_initialization=True,
        )
        models, params, masters, optimizers = {}, {}, {}, {}
        for name in ("baseline", "nested", "direct"):
            torch.manual_seed(4321)
            torch.cuda.manual_seed_all(4321)
            model = _NativeModel(cfg, tp).to(device)
            # Match the recipe's static compile entry before FSDP hooks are installed.
            model.compile(dynamic=False)
            native = SimpleNamespace(fully_shard=fully_shard)
            layer = model.layers[0]
            child = layer.mlp.linear_fc2
            ctx = shard_fc2_before_parent(native, ((layer, child),)) if name != "baseline" else nullcontext()
            with ctx:
                # Same parent-first call intercepted by the production hook;
                # explicit prefetch on native TransformerLayer boundaries.
                previous = None
                for unit in model.layers:
                    native.fully_shard(unit, mesh=mesh, reshard_after_forward=True)
                    unit.set_modules_to_backward_prefetch([previous] if previous else [])
                    previous = unit
                native.fully_shard(model, mesh=mesh, reshard_after_forward=True)
            if name != "baseline":
                groups = child._get_fsdp_state()._fsdp_param_groups
                assert len(groups) == 1 and len(groups[0].fsdp_params) == 1
            models[name] = model
            params[name] = dict(model.named_parameters())
            # FP32 GPU masters and Adam state; no training CPU offload.
            masters[name] = {k: nn.Parameter(v.to_local().detach().float().clone())
                             for k, v in params[name].items()}
            optimizers[name] = torch.optim.AdamW(masters[name].values(), lr=1e-3)
        assert params["baseline"].keys() == params["nested"].keys() == params["direct"].keys()
        for k in params["baseline"]:
            for name in ("nested", "direct"):
                _assert_equivalent(params[name][k].to_local(), params["baseline"][k].to_local(), exact=True)

        counts = {name: {"ag": 0, "split": 0} for name in models}
        current = {"name": None}
        native_split, native_ag = torch.ops.fsdp.split_with_sizes_copy, dist.all_gather_into_tensor

        def split(*args, **kwargs):
            counts[current["name"]]["split"] += 1
            return native_split(*args, **kwargs)

        def ag(*args, **kwargs):
            counts[current["name"]]["ag"] += 1
            return native_ag(*args, **kwargs)

        selected = models["direct"].layers[0].mlp.linear_fc2
        with ExitStack() as stack:
            stack.enter_context(ffn_norm_replay())
            stack.enter_context(single_parameter_all_gather((selected,)))
            stack.enter_context(patch.object(torch.ops.fsdp, "split_with_sizes_copy", split))
            stack.enter_context(patch.object(dist, "all_gather_into_tensor", ag))
            for step in range(3):
                for model in models.values():
                    model.zero_grad(set_to_none=True)
                for micro in range(4):
                    generator = torch.Generator(device=device).manual_seed(12345 + rank * 500 + step * 10 + micro)
                    seed = torch.randn((64, 1, 4096), device=device, dtype=torch.bfloat16, generator=generator)
                    ys, xgrads = {}, {}
                    for name, model in models.items():
                        current["name"] = name
                        x = seed.detach().clone().requires_grad_(True)
                        y = model(x)
                        if name == "direct":
                            # Stress reuse on the AG allocation stream while the
                            # direct output can still be consumed on the default stream.
                            streams = selected._get_fsdp_state()._comm_ctx
                            with torch.cuda.stream(streams.all_gather_copy_in_stream):
                                scratch = torch.empty((4096, 12288), dtype=torch.bfloat16, device=device)
                                scratch.fill_(float("nan"))
                                del scratch
                        y.float().square().mean().backward()
                        ys[name], xgrads[name] = y.detach(), x.grad.detach()
                    for name in ("nested", "direct"):
                        _assert_equivalent(ys[name], ys["baseline"], exact=False)
                        _assert_equivalent(xgrads[name], xgrads["baseline"], exact=False)
                        for k in params[name]:
                            assert params[name][k].grad is not None
                            _assert_equivalent(params[name][k].grad.to_local(),
                                               params["baseline"][k].grad.to_local(), exact=False)
                    _assert_equivalent(ys["direct"], ys["nested"], exact=True)
                    _assert_equivalent(xgrads["direct"], xgrads["nested"], exact=True)
                    for k in params["direct"]:
                        _assert_equivalent(params["direct"][k].grad.to_local(),
                                           params["nested"][k].grad.to_local(), exact=True)
                for name in models:
                    for k, p in params[name].items():
                        masters[name][k].grad = p.grad.to_local().detach().float().clone()
                    optimizers[name].step()
                    for k, p in params[name].items():
                        with torch.no_grad():
                            p.to_local().copy_(masters[name][k].detach().to(torch.bfloat16))
                    optimizers[name].zero_grad(set_to_none=True)
                for name in ("nested", "direct"):
                    for k in params[name]:
                        _assert_equivalent(params[name][k].to_local(), params["baseline"][k].to_local(), exact=False)
                        _assert_equivalent(masters[name][k], masters["baseline"][k], exact=False)
                        for field in ("exp_avg", "exp_avg_sq"):
                            _assert_equivalent(optimizers[name].state[masters[name][k]][field],
                                               optimizers["baseline"].state[masters["baseline"][k]][field], exact=False)
                for k in params["direct"]:
                    _assert_equivalent(params["direct"][k].to_local(), params["nested"][k].to_local(), exact=True)
                    _assert_equivalent(masters["direct"][k], masters["nested"][k], exact=True)
                    for field in ("exp_avg", "exp_avg_sq"):
                        _assert_equivalent(optimizers["direct"].state[masters["direct"][k]][field],
                                           optimizers["nested"].state[masters["nested"][k]][field], exact=True)
        assert counts["nested"]["ag"] == counts["direct"]["ag"] > 0
        assert counts["nested"]["split"] - counts["direct"]["split"] == 3 * 4 * 2
        torch.cuda.synchronize()
        print(f"NATIVE_TE_FC2_GATE_PASS rank={rank} counts={counts}", flush=True)
    finally:
        dist.destroy_process_group()
