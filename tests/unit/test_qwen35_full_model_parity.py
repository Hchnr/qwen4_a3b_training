"""CPU proof that the opt-in shard recorder is complete and non-mutating."""
import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from qwen_sft.megatron.full_model_parity import FullModelParity


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Parameter(torch.tensor([1.0, -0.5, 2.0], dtype=torch.bfloat16))
        self.second = nn.Parameter(torch.tensor([[3.0, 0.25]], dtype=torch.bfloat16))


class FakeInner:
    def __init__(self, model):
        self.param_groups = [{"params": list(model.parameters()), "lr": 0.1, "betas": (0.9, 0.95), "step": 0}]
        self.state = {p: {"exp_avg": torch.zeros_like(p, dtype=torch.float32),
                          "exp_avg_sq": torch.zeros_like(p, dtype=torch.float32),
                          "master_param": torch.zeros_like(p, dtype=torch.int16)} for p in model.parameters()}


class FakeWrapper:
    def __init__(self, model):
        self.optimizer = FakeInner(model)

    def prepare_grads(self):
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                param.decoupled_grad = None if param.grad is None else param.grad.float()
                param.grad = None
        return False

    def step_with_ready_grads(self):
        for group in self.optimizer.param_groups:
            group["step"] += 1
            for param in group["params"]:
                state = self.optimizer.state[param]
                state["exp_avg"].add_(param.decoupled_grad)
                state["exp_avg_sq"].add_(param.decoupled_grad.square())
                state["master_param"].add_(1)
                param.data.sub_(param.decoupled_grad.to(param.dtype) * group["lr"])
                param.decoupled_grad = None
        return True

    def step(self):
        assert not self.prepare_grads()
        return self.step_with_ready_grads()


def _feed(model, step):
    for index, param in enumerate(model.parameters()):
        param.grad = torch.full_like(param, (step + 1) * (index + 1) / 4)


def _check_manifest(path):
    manifest = json.loads(path.read_text())
    data = (path.parent / manifest["binary"]).read_bytes()
    cursor = 0
    for entry in manifest["entries"]:
        assert entry["offset"] == cursor
        payload = data[cursor:cursor + entry["nbytes"]]
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
        cursor += entry["nbytes"]
    assert cursor == len(data)
    return manifest


def test_full_shard_capture_covers_all_parameters_and_does_not_change_updates(tmp_path):
    reference, candidate = FakeModel(), FakeModel()
    plain, wrapped = FakeWrapper(reference), FakeWrapper(candidate)
    probe = FullModelParity(candidate, wrapped, tmp_path / "parity", 0, 3, _allow_cpu_for_test=True)
    probe.install()
    for step in range(3):
        _feed(reference, step)
        _feed(candidate, step)
        assert plain.step() and wrapped.step()
        for a, b in zip(reference.parameters(), candidate.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq", "master_param"):
                torch.testing.assert_close(plain.optimizer.state[a][key], wrapped.optimizer.state[b][key], rtol=0, atol=0)
    probe.close()
    root = tmp_path / "parity" / "rank-00000"
    assert json.loads((root / "complete.json").read_text())["steps"] == 3
    assert {entry["name"] for entry in _check_manifest(root / "initial-weights.json")["entries"]} == {"first", "second"}
    for step in range(1, 4):
        prefix = f"step-{step:03d}"
        assert {e["name"] for e in _check_manifest(root / f"{prefix}-grad.json")["entries"]} == {"first", "second"}
        assert {e["name"] for e in _check_manifest(root / f"{prefix}-weights.json")["entries"]} == {"first", "second"}
        opt = _check_manifest(root / f"{prefix}-optimizer.json")
        assert {e["name"] for e in opt["entries"]} == {
            f"{param}::{field}" for param in ("first", "second")
            for field in ("exp_avg", "exp_avg_sq", "master_param")
        }
        assert opt["metadata"]["groups"][0]["values"]["step"] == step
    with pytest.raises(FileExistsError):
        FullModelParity(candidate, wrapped, tmp_path / "parity", 0, 3, _allow_cpu_for_test=True)


def test_missing_gradient_fails_before_update_without_complete_marker(tmp_path):
    model = FakeModel()
    wrapper = FakeWrapper(model)
    probe = FullModelParity(model, wrapper, tmp_path / "parity", 0, 1, _allow_cpu_for_test=True)
    probe.install()
    model.first.grad = torch.ones_like(model.first)
    with pytest.raises(ValueError, match="Missing FP32 decoupled optimizer gradient"):
        wrapper.step()
    assert not (Path(tmp_path) / "parity" / "rank-00000" / "complete.json").exists()
    assert wrapper.optimizer.param_groups[0]["step"] == 0


def test_diagnostic_scope_rejects_unrelated_training_modes(tmp_path):
    from dataclasses import replace
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.full_model_parity import validate_parity_settings

    path = Path(__file__).resolve().parents[2] / "configs/run/qwen35_bf16_24576_g24_flashqla_lrope_visionstack_ffn12_parity3_baseline.toml"
    cfg = load_run_settings(path)
    valid = dict(world_size=8, directory=str(tmp_path / "new"), init=Path("/tmp/init"), resume=None, no_checkpoint=True)
    assert validate_parity_settings(cfg, **valid) == tmp_path / "new"
    for settings in (
        replace(cfg, train=replace(cfg.train, train_iters=4)),
        replace(cfg, train=replace(cfg.train, optimizer_cpu_offload=True)),
        replace(cfg, train=replace(cfg.train, global_batch_size=32)),
        replace(cfg, sft=replace(cfg.sft, pack_token_budget=16128)),
        replace(cfg, data=replace(cfg.data, balance_fixed_packs=False)),
        replace(cfg, model=replace(cfg.model, text_only=True)),
    ):
        with pytest.raises(ValueError, match="restricted"):
            validate_parity_settings(settings, **valid)
    for update in ({"world_size": 2}, {"init": None}, {"resume": Path("/tmp/old")}, {"no_checkpoint": False}):
        with pytest.raises(ValueError, match="restricted"):
            validate_parity_settings(cfg, **{**valid, **update})
    with pytest.raises(ValueError, match="absolute"):
        validate_parity_settings(cfg, **{**valid, "directory": "relative"})
