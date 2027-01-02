import json
import sys
import types

import pytest

from qwen_sft.assets import QWEN4_HF_REVISION
from qwen_sft.megatron.telemetry import _timed, megatron_phase_timing
from qwen_sft.telemetry import (
    PhaseRecorder,
    SwanLabSession,
    TrainingTelemetry,
    dense_coefficients,
    dense_flop_breakdown,
    dense_geometry,
    dense_useful_flops,
    sqrt_loss_metrics,
    step_metrics,
    telemetry_enabled,
    validate_sqrt_loss_report,
)


def test_sqrt_loss_checks_each_packed_dialogue_and_the_reduced_update():
    validate_sqrt_loss_report([100, 400, 1600], 2100, 210., 70.)
    # The loss values 1, 2 and 4 have total weights 10, 20 and 40.
    metrics = sqrt_loss_metrics(3., numerator=210., denominator=70., token_sum=7300., supervised_tokens=2100)
    assert metrics["train/token_loss"] == pytest.approx(7300 / 2100)
    assert metrics["train/weighted_loss_sum"] == 210.
    assert metrics["train/loss_weight_sum"] == 70.
    with pytest.raises(ValueError, match="Global sqrt loss"):
        sqrt_loss_metrics(7300 / 2100, numerator=210., denominator=70., token_sum=7300., supervised_tokens=2100)


@pytest.mark.parametrize("counts,tokens,numerator,denominator", [
    ([100, 400, 1600], 2100, 210., 2100 ** 0.5),  # one pack is not one sample
    ([2, 3], 5, 3., 3.),  # truncated weight sum
    ([100, 400], 499, 1., 30.),
    ([100], 100, float("nan"), 10.),
    ([], 0, 0., 0.),
])
def test_sqrt_loss_rejects_invalid_packs(counts, tokens, numerator, denominator):
    with pytest.raises(ValueError, match="Invalid sqrt loss"):
        validate_sqrt_loss_report(counts, tokens, numerator, denominator)


class _FakeSwanLab:
    def __init__(self, *, fail_init=False):
        self.calls = []
        self.fail_init = fail_init

    def login(self, **kwargs):
        self.calls.append(("login", kwargs))

    def init(self, **kwargs):
        self.calls.append(("init", kwargs))
        if self.fail_init:
            raise RuntimeError("no network")

    def log(self, data, step=None):
        self.calls.append(("log", data, step))

    def finish(self, **kwargs):
        self.calls.append(("finish", kwargs))


def _clear_env(monkeypatch):
    for key in (
        "QWEN_SFT_TELEMETRY", "SWANLAB_MODE", "SWANLAB_API_KEY", "SWANLAB_PROJECT",
        "SWANLAB_NAME", "SWANLAB_HOST", "SWANLAB_WORKSPACE", "SWANLAB_GROUP",
        "SWANLAB_TAGS", "SWANLAB_ID", "SWANLAB_RESUME", "SWANLAB_DESCRIPTION",
    ):
        monkeypatch.delenv(key, raising=False)


def test_telemetry_enabled_requires_explicit_environment(monkeypatch):
    _clear_env(monkeypatch)
    assert not telemetry_enabled()
    monkeypatch.setenv("QWEN_SFT_TELEMETRY", "1")
    assert telemetry_enabled()
    monkeypatch.setenv("QWEN_SFT_TELEMETRY", "0")
    assert not telemetry_enabled()
    monkeypatch.delenv("QWEN_SFT_TELEMETRY")
    monkeypatch.setenv("SWANLAB_MODE", "off")
    assert not telemetry_enabled()
    monkeypatch.setenv("SWANLAB_MODE", "local")
    assert telemetry_enabled()
    _clear_env(monkeypatch)
    monkeypatch.setenv("SWANLAB_API_KEY", "key")
    assert telemetry_enabled()


def test_phase_recorder_accumulates_only_while_active():
    recorder = PhaseRecorder()
    recorder.record("ignored", 1.0)
    with recorder.phase("ignored"):
        pass
    assert recorder.seconds == {}
    recorder.begin()
    with recorder.phase("forward_backward"):
        pass
    recorder.record("forward_backward", 0.25)
    seconds = recorder.end()
    assert seconds["forward_backward"] >= 0.25
    assert recorder.calls == {"forward_backward": 2}
    assert not recorder.active


def test_timed_wrapper_is_noop_when_inactive():
    recorder = PhaseRecorder()

    def value():
        return 7

    wrapped = _timed(recorder, value, "work")
    assert wrapped() == 7 and recorder.calls == {}
    recorder.begin()
    assert wrapped() == 7
    assert recorder.calls == {"work": 1}
    recorder.end()


def test_dense_coefficients_and_flops_match_reference_formula():
    cfg = {
        "text_config": {
            "layer_types": ["full_attention", "linear_attention"],
            "num_attention_heads": 2, "head_dim": 4,
            "linear_num_value_heads": 2, "linear_key_head_dim": 3, "linear_value_head_dim": 5,
        },
        "vision_config": {"depth": 2, "hidden_size": 8, "spatial_merge_size": 2},
    }
    weights = {
        "model.language_model.layers.0.mlp.weight": 10,
        "model.language_model.layers.0.linear_attn.weight": 20,
        "model.language_model.layers.1.self_attn.weight": 30,
        "lm_head.weight": 40,
        "model.visual.blocks.0.weight": 50,
        "model.visual.merger.weight": 60,
    }
    coefficients = dense_coefficients(cfg, weights)
    assert coefficients["linear_per_token"] == 6 * (10 + 20 + 30 + 40) + 21 * 1 * (2 * 3 * 5)
    assert coefficients["causal_per_pair"] == 12 * 1 * (2 * 4)
    assert coefficients["vision_per_patch"] == 6 * 50
    assert coefficients["vision_per_merge"] == 6 * 60
    assert coefficients["vision_quadratic"] == 12 * 2 * 8
    assert coefficients["merge_unit"] == 4

    rows = [{"sequence_length": 10, "supervised_tokens": 4,
             "samples": [{"sequence_length": 10, "grid": [[1, 2, 2]]}]}]
    expected = (
        coefficients["linear_per_token"] * 10
        + coefficients["causal_per_pair"] * 55
        + coefficients["vision_per_patch"] * 4
        + coefficients["vision_per_merge"] * 1
        + coefficients["vision_quadratic"] * 16
    )
    assert dense_useful_flops(coefficients, rows) == expected
    geometry = dense_geometry(rows, merge_unit=coefficients["merge_unit"])
    assert geometry["tokens"] == 10 and geometry["causal_pairs"] == 55
    assert geometry["vision_patch_count"] == 4 and geometry["vision_merge_tokens"] == 1
    breakdown = dense_flop_breakdown(coefficients, geometry)
    assert sum(breakdown.values()) == expected
    assert set(breakdown) == {"dense_mlp", "gdn", "language_attention", "lm_head", "vision"}
    rows[0]["supervised_tokens"] = 3
    compact = dense_flop_breakdown(coefficients, dense_geometry(rows, merge_unit=coefficients["merge_unit"]),
                                   supervised_output=True)
    assert compact["lm_head"] == coefficients["lm_head_per_token"] * 3
    assert compact | {"lm_head": breakdown["lm_head"]} == breakdown
    assert dense_useful_flops(coefficients, rows, supervised_output=True) == sum(compact.values())



def test_megatron_phase_timing_records_train_step_phases(monkeypatch):
    recorder = PhaseRecorder()
    package = types.ModuleType("megatron")
    training_package = types.ModuleType("megatron.training")
    training = types.ModuleType("megatron.training.training")
    training_package.training = training
    package.training = training_package

    class _Optimizer:
        def __init__(self):
            self.updates = 0

        def step(self, *args, **kwargs):
            self.updates += 1

    def train_step(forward_step_func, data_iterator, model, optimizer, scheduler, config,
                   forward_backward_func, *args, **kwargs):
        forward_backward_func()
        optimizer.step()
        return {"lm loss": 1.0}

    training.train_step = train_step
    monkeypatch.setitem(sys.modules, "megatron", package)
    monkeypatch.setitem(sys.modules, "megatron.training", training_package)
    monkeypatch.setitem(sys.modules, "megatron.training.training", training)

    optimizer = _Optimizer()
    recorder.begin()
    with megatron_phase_timing(recorder):
        result = training.train_step(None, None, None, optimizer, None, None, lambda: None)
    phases = recorder.end()
    assert result == {"lm loss": 1.0} and optimizer.updates == 1
    assert {"native_train_step", "forward_backward", "optimizer_step"} <= set(phases)
    assert phases["native_train_step"] >= 0


def test_step_metrics_computes_throughput_and_mfu():
    geometry = {
        "tokens": 1600, "nonpadding_tokens": 1600, "padding_tokens": 400, "physical_tokens": 2000,
        "supervised_tokens": 800, "samples": 16, "images": 4, "questions": 16,
        "sequence_length_sum": 1600, "sequence_length_count": 16, "causal_pairs": 8000,
        "vision_patch_count": 64, "vision_merge_tokens": 16, "vision_square_sum": 128,
    }
    breakdown = {"dense_mlp": 100.0, "gdn": 50.0, "language_attention": 25.0, "lm_head": 25.0, "vision": 10.0}
    metrics = step_metrics(
        loss=1.5, grad_norm=0.25, learning_rate=1e-5, elapsed_seconds=2.0,
        physical_tokens=2000, nonpadding_tokens=1600, supervised_tokens=800,
        useful_flops=989.4e12 * 8 * 2, world_size=8, peak_bf16_tflops=989.4,
        memory_allocated=60, memory_reserved=64, questions=16, consumed_samples=64,
        geometry=geometry, flop_breakdown=breakdown,
        mfu_coefficients={"linear_per_token": 123.0, "merge_unit": 4},
        megatron_tflops_per_gpu=100.0,
        memory_current_allocated=50, memory_current_reserved=56, memory_free=8, memory_total=80,
    )
    assert metrics["physical_tokens_per_second"] == 1000
    assert metrics["nonpadding_tokens_per_second"] == 800
    assert metrics["supervised_tokens_per_second"] == 400
    assert metrics["questions_per_second"] == 8
    assert metrics["mfu_percent"] == pytest.approx(100.0)
    assert metrics["mfu/useful_percent"] == pytest.approx(100.0)
    assert metrics["mfu/model_percent"] == pytest.approx(100 * 100.0 / 989.4)
    assert metrics["train/loss"] == 1.5 and metrics["throughput/nonpadding_tokens_per_second"] == 800
    assert metrics["tokens/padding"] == 400 and metrics["tokens/padding_fraction"] == 0.2
    assert metrics["geometry/sequence_length_mean"] == 100
    assert metrics["geometry/samples"] == 16 and metrics["throughput/samples_per_second"] == 8
    assert metrics["flops/dense_mlp"] == 100.0
    assert metrics["flops/useful_share_percent/dense_mlp"] == pytest.approx(100 * 100 / 210)
    assert metrics["mfu/coefficient/linear_per_token"] == 123.0
    assert metrics["mfu/peak_bf16_tflops_per_gpu"] == 989.4 and metrics["mfu/world_size"] == 8
    assert metrics["memory/allocated_gib"] == 50 and metrics["memory/peak_allocated_gib"] == 60
    assert metrics["memory/cache_gib"] == 6 and metrics["memory/used_ratio"] == 0.9
    assert metrics["consumed_samples"] == 64


def test_swanlab_session_forwards_environment_and_closes(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("SWANLAB_MODE", "online")
    monkeypatch.setenv("SWANLAB_API_KEY", "secret")
    monkeypatch.setenv("SWANLAB_HOST", "https://swan.example")
    monkeypatch.setenv("SWANLAB_PROJECT", "qwen-sft-test")
    monkeypatch.setenv("SWANLAB_NAME", "qwen35")
    monkeypatch.setenv("SWANLAB_WORKSPACE", "team")
    monkeypatch.setenv("SWANLAB_GROUP", "mfu")
    monkeypatch.setenv("SWANLAB_TAGS", "qwen35, 8gpu")
    fake = _FakeSwanLab()
    session = SwanLabSession.open(tmp_path, {"world_size": 8}, module=fake)
    assert session is not None
    init = next(call for call in fake.calls if call[0] == "init")[1]
    assert init["mode"] == "online" and init["project"] == "qwen-sft-test"
    assert init["name"] == "qwen35" and init["workspace"] == "team" and init["group"] == "mfu"
    assert init["tags"] == ["qwen35", "8gpu"]
    assert init["config"] == {"world_size": 8}
    assert ("login", {"api_key": "secret", "host": "https://swan.example"}) in fake.calls
    session.log({"loss": 1.0}, 3)
    session.close()
    assert ("log", {"loss": 1.0}, 3) in fake.calls
    finish = [call for call in fake.calls if call[0] == "finish"]
    assert finish == [("finish", {"state": "success"})]


def test_swanlab_failures_fall_back_without_breaking_training(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("SWANLAB_MODE", "online")
    session = SwanLabSession.open(tmp_path, {}, module=_FakeSwanLab(fail_init=True))
    assert session is None

    monkeypatch.setenv("SWANLAB_MODE", "disabled")
    assert SwanLabSession.open(tmp_path, {}, module=_FakeSwanLab()) is None


def test_training_telemetry_writes_local_jsonl_and_swanlab(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("QWEN_SFT_TELEMETRY", "1")
    monkeypatch.setenv("SWANLAB_MODE", "online")
    monkeypatch.setenv("SWANLAB_PROJECT", "qwen-sft-test")
    fake = _FakeSwanLab()
    snapshot = {"world_size": 2, "settings": {"train": {"global_batch_size": 4}}}
    telemetry = TrainingTelemetry(
        tmp_path, snapshot, rank=0, swanlab_module=fake,
        flop_counter=lambda rows: 989.4e12 * 2 * 2,
    )
    telemetry.begin_step()
    with telemetry.track("forward_backward"):
        pass
    phases = telemetry.end_step()
    telemetry.record_step(1, metrics_inputs={
        "loss": 1.25, "grad_norm": 0.5, "learning_rate": 1e-5, "elapsed_seconds": 0.1,
        "physical_tokens": 100, "nonpadding_tokens": 80, "supervised_tokens": 40,
        "useful_flops": 989.4e12 * 2 * 2, "world_size": 2,
        "memory_allocated": 40, "memory_reserved": 44, "questions": 4, "consumed_samples": 4,
    }, phase_seconds=phases)
    telemetry.flush_step(2.0)
    telemetry.close()

    rows = [json.loads(line) for line in (tmp_path / "telemetry" / "steps.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["iteration"] == 1
    assert rows[0]["mfu_percent"] == pytest.approx(100.0)
    assert rows[0]["mfu/useful_percent"] == pytest.approx(100.0)
    assert rows[0]["physical_tokens_per_second"] == 50
    assert rows[0]["phase_forward_backward_seconds"] >= 0
    assert rows[0]["phase/forward_backward_seconds"] >= 0
    assert "phase_forward_backward_fraction" in rows[0]
    assert "phase/forward_backward_fraction" in rows[0]
    assert rows[0]["phase/forward_backward_calls"] == 1
    logs = [call for call in fake.calls if call[0] == "log"]
    assert len(logs) == 1 and logs[0][2] == 1 and logs[0][1]["loss"] == 1.25
    assert any(call[0] == "finish" for call in fake.calls)


@pytest.mark.parametrize("dialogue", [True, False])
def test_qwen4_dialogue_telemetry_omits_unaudited_mfu(tmp_path, monkeypatch, dialogue):
    _clear_env(monkeypatch)
    monkeypatch.setenv("SWANLAB_MODE", "online")
    fake = _FakeSwanLab()
    snapshot = {"world_size": 16, "settings": {
        "model": {"hf_revision": QWEN4_HF_REVISION},
        "data": {"dialogue": {"plan": "/dialogue-plan"} if dialogue else None},
    }}
    telemetry = TrainingTelemetry(tmp_path, snapshot, swanlab_module=fake)
    rows = [{
        "sequence_length": 4000, "padding_tokens": 96, "supervised_tokens": 400,
        "samples": [{"sequence_length": 3000, "grid": [[2, 4, 4]]}, {"sequence_length": 1000}],
    }]
    counts = telemetry.local_counts(rows)
    telemetry.record_step(1, metrics_inputs={
        "loss": 0.9, "grad_norm": 0.25, "learning_rate": 2e-5,
        "elapsed_seconds": 2.0, "physical_tokens": counts["physical_tokens"],
        "nonpadding_tokens": counts["nonpadding_tokens"], "supervised_tokens": counts["supervised_tokens"],
        "geometry": counts, "extra_metrics": {"data_mix/reasoning_vqa_fraction": 0.5},
    }, phase_seconds={"forward_backward": 1.5})
    telemetry.flush_step(megatron_tflops_per_gpu=150.0)
    telemetry.close()

    row = json.loads((tmp_path / "telemetry" / "steps.jsonl").read_text())
    assert row["train/loss"] == 0.9
    assert row["train/grad_norm"] == 0.25
    assert row["throughput/nonpadding_tokens_per_second"] == 2000
    assert row["throughput/supervised_tokens_per_second"] == 200
    assert row["mfu/count/vision_patch_count"] == 32
    assert row["data_mix/reasoning_vqa_fraction"] == 0.5
    assert row["phase/forward_backward_seconds"] == 1.5
    assert "mfu/useful_mfu_percent" not in row
    if dialogue:
        assert row["mfu/incomplete"] == 1
        assert "mfu/model_tflops_per_gpu" not in row and "mfu/model_percent" not in row
    else:
        assert "mfu/incomplete" not in row
        assert row["mfu/model_tflops_per_gpu"] == 150
    assert next(call[1] for call in fake.calls if call[0] == "log")["train/loss"] == 0.9


def test_nonzero_rank_does_not_write_or_upload(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("QWEN_SFT_TELEMETRY", "1")
    monkeypatch.setenv("SWANLAB_MODE", "online")
    fake = _FakeSwanLab()
    telemetry = TrainingTelemetry(tmp_path, {"world_size": 2}, rank=1, swanlab_module=fake)
    assert telemetry.enabled
    telemetry.begin_step()
    with telemetry.track("forward_backward"):
        pass
    assert telemetry.end_step() == {}
    telemetry.record_step(1, metrics_inputs={"loss": 1.0}, phase_seconds={})
    telemetry.log_step(1, {"loss": 1.0, "elapsed_seconds": 1.0})
    telemetry.close()
    assert fake.calls == []
    assert not (tmp_path / "telemetry").exists()


def test_disabled_telemetry_is_a_noop(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("QWEN_SFT_TELEMETRY", "0")
    telemetry = TrainingTelemetry(tmp_path, {"world_size": 1}, rank=0)
    assert not telemetry.enabled
    telemetry.begin_step()
    telemetry.record_step(1, metrics_inputs={"loss": 1.0})
    telemetry.close()
    assert not (tmp_path / "telemetry").exists()
