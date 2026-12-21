"""Opt-in CPU coverage of the pinned Megatron checkpoint/loader boundary."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from qwen4_train.checkpoint import load_completion, prepare_resume_checkpoint
from qwen4_train.config import load_run_settings
from qwen4_train.data.loader import Fetched, TransactionalLoader
from qwen4_train.data.schedule import SourceSchedule

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN4_MEGATRON_CPU_CONTRACT") != "1",
    reason="set QWEN4_MEGATRON_CPU_CONTRACT=1 with the pinned Megatron checkout on PYTHONPATH",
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

    from qwen4_train.megatron.callbacks import ActionTrainCallback
    from qwen4_train.megatron.provider import Action58DatasetConfig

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
