"""Two-rank BF16 comparison for nested FSDP FC2 and direct receive."""
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.fsdp_fc2 import shard_fc2_before_parent
from qwen_sft.megatron.fsdp_single_all_gather import single_parameter_all_gather


class _FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.linear_fc1 = nn.Linear(16, 64, bias=False)
        self.linear_fc2 = nn.Linear(32, 16, bias=False)

    def forward(self, x):
        a, b = self.linear_fc1(self.norm(x)).chunk(2, dim=-1)
        # Real recipe reconstructs SwiGLU input before FC2 backward.
        z = checkpoint(lambda a, b: torch.nn.functional.silu(a) * b, a, b, use_reentrant=False)
        return x + self.linear_fc2(z)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_FFN(), _FFN()])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _rank(rank, root):
    dist.init_process_group("gloo", init_method=(Path(root) / "pg").as_uri(), rank=rank, world_size=2)
    try:
        expected = []
        observations = []
        for mode in ("baseline", "nested", "direct"):
            torch.manual_seed(4321)
            mesh = init_device_mesh("cpu", (2,))
            model = _Model().to(dtype=torch.bfloat16)
            native = SimpleNamespace(fully_shard=fully_shard)
            selected = model.layers[0].linear_fc2
            pairs = ((model.layers[0], selected),)
            ctx = shard_fc2_before_parent(native, pairs) if mode != "baseline" else nullcontext()
            with ctx:
                for layer in model.layers:
                    native.fully_shard(layer, mesh=mesh, reshard_after_forward=True)
                native.fully_shard(model, mesh=mesh, reshard_after_forward=True)
            if mode != "baseline":
                assert len(selected._get_fsdp_state()._fsdp_param_groups[0].fsdp_params) == 1
            params = dict(model.named_parameters())
            # FP32 master/Adam state reproduces the relevant optimizer ownership
            # without relying on GPU-only Transformer Engine.
            masters = {name: nn.Parameter(p.to_local().detach().float().clone()) for name, p in params.items()}
            optimizer = torch.optim.AdamW(masters.values(), lr=0.001)
            direct = single_parameter_all_gather((selected,)) if mode == "direct" else nullcontext()
            counts = {"ag": 0, "split": 0}
            native_split, native_ag = torch.ops.fsdp.split_with_sizes_copy, dist.all_gather_into_tensor

            def split(*args, **kwargs):
                counts["split"] += 1
                return native_split(*args, **kwargs)

            def ag(*args, **kwargs):
                counts["ag"] += 1
                return native_ag(*args, **kwargs)

            got = []
            with direct, patch.object(torch.ops.fsdp, "split_with_sizes_copy", split), patch.object(dist, "all_gather_into_tensor", ag):
                for step in range(3):
                    model.zero_grad(set_to_none=True)
                    for micro in range(4):
                        generator = torch.Generator().manual_seed(12345 + rank * 500 + step * 10 + micro)
                        x = torch.randn(4, 16, generator=generator).to(torch.bfloat16)
                        y = model(x)
                        y.float().square().mean().backward()
                        got.append(("fwd", y.detach().clone()))
                        got.extend(("grad:" + name, p.grad.to_local().detach().clone()) for name, p in params.items())
                    for name, p in params.items():
                        masters[name].grad = p.grad.to_local().detach().float().clone()
                    optimizer.step()
                    for name, p in params.items():
                        with torch.no_grad():
                            p.to_local().copy_(masters[name].detach().to(torch.bfloat16))
                        got.append(("parameter:" + name, p.to_local().detach().clone()))
                        got.append(("master:" + name, masters[name].detach().clone()))
                        got.append(("adam_m:" + name, optimizer.state[masters[name]]["exp_avg"].detach().clone()))
                        got.append(("adam_v:" + name, optimizer.state[masters[name]]["exp_avg_sq"].detach().clone()))
                    optimizer.zero_grad(set_to_none=True)
            if mode == "baseline":
                expected = got
            else:
                assert len(got) == len(expected)
                for (name, actual), (ref_name, reference) in zip(got, expected, strict=True):
                    assert name == ref_name
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            observations.append(counts)
        assert observations[1]["ag"] == observations[2]["ag"]
        assert observations[1]["split"] - observations[2]["split"] == 3 * 4 * 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.__version__.startswith("2.12.0a0+0291f960b6"), reason="requires pinned FSDP2")
def test_nested_fc2_direct_gather_matches_native(tmp_path):
    torch.multiprocessing.start_processes(_rank, args=(str(tmp_path),), nprocs=2, start_method="fork")


def test_native_te_fc2_selection_accepts_real_meta_module(monkeypatch):
    from megatron.core.extensions.transformer_engine import TERowParallelLinear
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from qwen_sft.megatron.fsdp_fc2 import select_qwen35_fc2

    cfg = TransformerConfig(num_layers=64, hidden_size=4096, num_attention_heads=16,
                            ffn_hidden_size=12288, bf16=True, params_dtype=torch.bfloat16,
                            init_model_with_meta_device=True, perform_initialization=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fc2 = TERowParallelLinear(12288, 4096, config=cfg, init_method=lambda _: None,
                               input_is_parallel=True, skip_bias_add=True, bias=False,
                               is_expert=False, pg_collection=ProcessGroupCollection())
    layers = nn.ModuleList(nn.Module() for _ in range(64))
    layers[1].mlp = nn.Module()
    layers[1].mlp.linear_fc2 = fc2
    model = SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers)))
    assert select_qwen35_fc2(model, (1,)) == ((layers[1], fc2),)
    assert fc2.bias.numel() == 0 and not fc2.bias.requires_grad
    assert tuple(dict(fc2.named_parameters())) == ("weight",)
