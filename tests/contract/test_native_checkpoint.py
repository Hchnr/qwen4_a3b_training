"""Opt-in CPU coverage of the pinned Megatron checkpoint/loader boundary."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_sft.checkpoint import load_completion, prepare_resume_checkpoint
from qwen_sft.config import load_run_settings
from qwen_sft.data.loader import Fetched, TransactionalLoader
from qwen_sft.data.schedule import SourceSchedule

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
    reason="set QWEN_MEGATRON_CPU_CONTRACT=1 with the pinned Megatron checkout on PYTHONPATH",
)


def _loader():
    return TransactionalLoader(
        SourceSchedule([1]),
        [[(0, 4), (4, 4)]],
        lambda candidate: Fetched(candidate.index, f"window-{candidate.index}", 0, {}),
        dp_rank=0,
        dp_size=1,
        grad_accumulation=2,
        fingerprints={"dataset": "native-checkpoint-contract"},
    )


def test_engram_probe_uses_owned_requested_rows_and_fp32_master():
    import torch
    from megatron.core.activation_policy.recompute.checkpointing import activation_recompute_context

    from qwen_sft.megatron.callbacks import _EngramRowsProbe

    embedding = torch.nn.Parameter(torch.ones(4, 2, dtype=torch.bfloat16))
    embedding.main_grad = torch.zeros(4, 2)
    shard = embedding.detach().flatten()[4:]
    master = shard.float()
    optimizer = SimpleNamespace(
        model_param_group_index_map={embedding: (0, 0)},
        optimizer=SimpleNamespace(param_groups=[{"params": [shard]}], param_to_inner_param={shard: master}),
        _local_param_range=lambda _: (4, 8),
    )
    probe = _EngramRowsProbe("ngram_embedding.weight", embedding, optimizer)
    probe.observe_rows(torch.tensor([0, 1]))
    with activation_recompute_context():
        probe.observe_rows(torch.tensor([2]))
    assert probe.result()["sampled_values"] == 0

    probe.observe_rows(torch.tensor([0, 2, 3, 3]))
    master[:2] += 0.0001
    embedding.main_grad[2, 0] = 0.25
    report = probe.result()
    assert report["sampled_rows"] == 2 and report["sampled_values"] == 4
    assert report["grad_max_abs"] == 0.25
    assert report["changed_values"] == 2 and report["changed_values_with_grad"] == 1
    assert report["weight_source"] == "fp32_master"
    assert torch.all(embedding == 1)
    probe.reset()
    assert probe.result()["sampled_values"] == 0


@pytest.mark.parametrize("compact", [False, True])
def test_router_metrics_aggregate_microbatches_and_truncate_speculative_updates(tmp_path, monkeypatch, compact):
    import torch
    from megatron.core.activation_policy.recompute.checkpointing import activation_recompute_context
    from megatron.core.transformer.moe import router
    from megatron.training.callbacks import CallbackContext
    from megatron.training.state import TrainState

    from qwen_sft.megatron.callbacks import ActionTrainCallback

    class ExampleRouter(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer_number = layer
            self.topk = 2
            self.config = SimpleNamespace(moe_pad_expert_input_to_capacity=False, num_moe_experts=3)

        def forward(self, routing_map):
            return None, routing_map

    def make_loader():
        def fetch(candidate):
            return Fetched(None, f"window-{candidate.index}", 0, {"sequence_length": 2 + candidate.global_id % 2})

        return TransactionalLoader(
            SourceSchedule([1]), [[(0, 4), (4, 4)]], fetch, dp_rank=0, dp_size=1,
            grad_accumulation=2, fingerprints={"dataset": "router-metrics-contract"},
        )

    monkeypatch.setattr(router, "TopKRouter", ExampleRouter)
    model = torch.nn.ModuleList((ExampleRouter(2), ExampleRouter(1)))
    context = CallbackContext(
        model=[model], optimizer=SimpleNamespace(param_groups=[{"lr": 0.01}]), train_state=TrainState(),
        loss_dict={"lm loss": torch.tensor(1.0)},
    )
    maps = [
        torch.tensor([[True, True, False], [True, False, True]]),
        torch.tensor([[False, True, True], [True, True, False], [False, False, True]]),
    ]
    if compact:
        maps = [
            torch.tensor([[0, 1], [0, 2]], dtype=torch.int32),
            torch.tensor([[1, 2], [0, 1], [2, -1]], dtype=torch.int32),
        ]

    def run_update(callback, loader, *, missing_call=False):
        callback.on_train_step_start(context)
        for index, routing_map in enumerate(maps):
            next(loader)
            for layer in model:
                if not missing_call or index == 0:
                    layer(routing_map)
                    with activation_recompute_context():
                        layer(routing_map)
        callback.on_train_step_end(context)
        context.train_state.iteration += 1

    loader = make_loader()
    callback = ActionTrainCallback(SimpleNamespace(loader=loader), tmp_path, None, router_metrics_interval=2)
    callback.on_train_start(context)
    for _ in range(2):
        run_update(callback, loader)
    durable_state = loader.save_state()
    for _ in range(2):
        run_update(callback, loader)
    callback.on_train_end(context)
    path = tmp_path / "router_metrics" / "dp_rank_00000.jsonl"
    original = path.read_text().splitlines()
    rows = [json.loads(line) for line in original]
    assert [(row["iteration"], row["global_id"], row["first_global_slot"]) for row in rows] == [(2, 0, 2), (4, 1, 6)]
    assert rows[0]["rank"] == 0 and rows[0]["microbatches"] == 2
    assert rows[0]["layers"] == [
        {"layer": layer, "tokens": 5, "topk": 2, "expert_counts": [3, 3, 3],
         "expected_assignments": 10, "actual_assignments": 9, "omitted_assignments": 1}
        for layer in (1, 2)
    ]

    loader = make_loader()
    loader.restore_state(durable_state)
    context.train_state.iteration = 2
    resumed = ActionTrainCallback(SimpleNamespace(loader=loader), tmp_path, 2, router_metrics_interval=2)
    resumed.on_train_start(context)
    assert path.read_text().splitlines() == original[:1]
    for _ in range(3):
        run_update(resumed, loader)
    with pytest.raises(RuntimeError, match="Router calls"):
        run_update(resumed, loader, missing_call=True)
    assert path.read_text().splitlines() == original
    resumed.on_train_end(context)


def test_native_checkpoint_saves_config_and_resumes_external_iterator(tmp_path):
    import torch
    import torch.distributed as dist
    import yaml
    from megatron.core.rerun_state_machine import (
        RerunDataIterator,
        RerunMode,
        destroy_rerun_state_machine,
        initialize_rerun_state_machine,
    )
    from megatron.training.callbacks import CallbackContext
    from megatron.training.checkpointing import (
        _resolve_load_iteration,
        maybe_load_dataloader_state,
        maybe_save_dataloader_state,
    )
    from megatron.training.config import DataConfig, DataloaderConfig
    from megatron.training.config.container import ConfigContainerBase
    from megatron.training.state import TrainState

    from qwen_sft.megatron.callbacks import ActionTrainCallback
    from qwen_sft.megatron.provider import Action58DatasetConfig

    @dataclass
    class CheckpointConfigHarness(ConfigContainerBase):
        data: DataConfig

    settings_path = Path(__file__).resolve().parents[2] / "configs" / "run" / "debug8.toml"
    dataset = Action58DatasetConfig(load_run_settings(settings_path))
    dataset._runtime.loader = loader = _loader()
    cfg = CheckpointConfigHarness(DataConfig(
        dataset=dataset,
        dataloader=DataloaderConfig(dataloader_type="external"),
    ))
    model_directory = tmp_path / "checkpoints" / "iter_0000001"
    model_directory.mkdir(parents=True)
    state_dir = str(tmp_path / "dataloader")
    trace_path = tmp_path / "trace" / "dp_rank_00000.jsonl"
    model = torch.nn.Linear(1, 1)
    context = CallbackContext(
        model=[model],
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        train_state=TrainState(),
        loss_dict={"lm loss": torch.tensor(1.0)},
    )
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    initialize_rerun_state_machine(mode=RerunMode.DISABLED)
    try:
        group = dist.group.WORLD
        native_iter = RerunDataIterator(loader)
        callback = ActionTrainCallback(dataset._runtime, tmp_path, None)
        callback.on_train_start(context)
        callback.on_train_step_start(context)
        for _ in range(loader.grad_accumulation):
            next(native_iter)
        callback.on_train_step_end(context)
        context.train_state.iteration = 1

        # Checkpoints write this YAML after the runtime has a live loader.
        config_path = model_directory / "run_config.yaml"
        cfg.to_yaml(config_path)
        data = yaml.safe_load(config_path.read_text())["data"]["dataset"]
        assert "_runtime" not in data
        assert data["settings"]["data"]["mode"] == "fixed"
        torch.save(context.train_state.state_dict(), model_directory / "train_state.pt")
        maybe_save_dataloader_state(
            native_iter, 1, state_dir, tp_group=group, pp_group=group, dp_group=group, cp_group=group,
        )
        context.durable_iteration = 1
        callback.on_checkpoint_saved(context)
        completion = load_completion(tmp_path, expected_dp_size=1)
        assert completion.iteration == 1
        assert completion.rank_states[0] == (
            Path(state_dir) / "iter_0000001" / "mp_rank_00" / "train_dataloader_dprank000.pt"
        )
        latest = model_directory.parent / "latest_train_state.pt"
        latest.write_bytes((model_directory / "train_state.pt").read_bytes()[:32])
        (model_directory.parent / "latest_checkpointed_iteration.txt").write_text("2\n")
        with pytest.raises(RuntimeError, match="Unable to load train state file"):
            _resolve_load_iteration(str(model_directory.parent), ckpt_step=1)
        resume_root = prepare_resume_checkpoint(tmp_path, completion)
        assert _resolve_load_iteration(str(resume_root), ckpt_step=1)[:2] == (1, False)

        expected = [next(native_iter) for _ in range(loader.grad_accumulation)]
        callback.on_train_step_end(context)
        loader.close()
        dataset._runtime.loader = restored = _loader()
        resumed_iter = RerunDataIterator(restored)
        maybe_load_dataloader_state(
            resumed_iter, completion.iteration, state_dir, pp_group=group, dp_group=group, strict=True,
        )
        ActionTrainCallback(dataset._runtime, tmp_path, completion.iteration).on_train_start(context)
        records = [json.loads(line) for line in trace_path.read_text().splitlines()]
        assert [record["global_id"] for record in records] == [0, 1]
        assert [next(resumed_iter) for _ in range(restored.grad_accumulation)] == expected
    finally:
        dataset._runtime.close()
        destroy_rerun_state_machine()
        dist.destroy_process_group()
