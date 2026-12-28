"""Opt-in capture against the real FSDP2/TE optimizer wrapper on CPU/Gloo."""
import json

import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.megatron.fsdp import _torch_fsdp2_adam_storage
from qwen_sft.megatron.full_model_parity import FullModelParity
from test_qwen35_gdn_core_recompute import cpu_group


def test_full_capture_matches_actual_fsdp_optimizer_parameter_identity(cpu_group, tmp_path, monkeypatch):
    from megatron.core import optimizer
    from megatron.core.optimizer import OptimizerConfig
    from transformer_engine.pytorch.optimizers import fused_adam

    monkeypatch.setattr(fused_adam, "te_device_type", lambda: "cpu")

    def cpu_fp32_init(self, inner, config, init_state_fn):
        optimizer.MegatronOptimizer.__init__(self, inner, config, init_state_fn)
        self._scale = torch.tensor([1.0])
        self.is_stub_optimizer = False

    monkeypatch.setattr(optimizer.FP32Optimizer, "__init__", cpu_fp32_init)
    model = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    fully_shard(model, mesh=init_device_mesh("cpu", (1,)))
    cfg = OptimizerConfig(bf16=True, params_dtype=torch.bfloat16, use_distributed_optimizer=False)
    with _torch_fsdp2_adam_storage(bf16_moments=False, master_remainders=True):
        inner = optimizer.Adam(model.parameters(), lr=1e-4)
        wrapped = optimizer.Float16OptimizerWithFloat16Params(inner, cfg, None, None)
        probe = FullModelParity(model, wrapped, tmp_path / "snapshots", 0, 1, _allow_cpu_for_test=True)
        probe.install()
        model(torch.ones((2, 8), dtype=torch.bfloat16)).float().sum().backward()

        def cpu_step():
            for group in inner.param_groups:
                for parameter in group["params"]:
                    inner.initialize_state(parameter)
                    state = inner.state[parameter]
                    state["exp_avg"].to_local().copy_(parameter.decoupled_grad.to_local())
                    state["exp_avg_sq"].to_local().copy_(parameter.decoupled_grad.to_local().square())
                    parameter.to_local().data.sub_(parameter.decoupled_grad.to_local().to(torch.bfloat16) / 100)

        monkeypatch.setattr(inner, "step", cpu_step)
        assert not wrapped.prepare_grads()
        assert wrapped.step_with_ready_grads()
        probe.close()
    directory = tmp_path / "snapshots" / "rank-00000"
    grad = json.loads((directory / "step-001-grad.json").read_text())
    state = json.loads((directory / "step-001-optimizer.json").read_text())
    assert [entry["name"] for entry in grad["entries"]] == ["weight"]
    assert grad["entries"][0]["dtype"] == "torch.float32"
    assert {entry["name"] for entry in state["entries"]} == {
        "weight::exp_avg", "weight::exp_avg_sq", "weight::master_param"
    }
