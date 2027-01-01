import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_sft.checkpoint import publish_completion
from tools import qwen38_checkpoint_cutover as cutover


@pytest.fixture
def scheduled_cutover(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    run = tmp_path / "original"
    training = run / "training"
    telemetry = training / "telemetry/steps.jsonl"
    telemetry.parent.mkdir(parents=True)
    config = tmp_path / "resume.toml"
    hosts = [f"node{i}" for i in range(7)]
    launch = {"nodes": hosts, "python": "/usr/bin/python", "pythonpath_prefix": "/overlay",
              "address": "192.0.2.4", "port": 29554, "config": "/original.toml",
              "init": "/initial", "local_checkpoint_cache": "/node-initial"}
    args = SimpleNamespace(
        run=run, resume_config=config, source_root=Path(__file__).resolve().parents[2] / "src",
        checkpoint_step=300, port=29555, wait_hours=1, check=False,
        old_code_sha="a" * 64, new_code_sha="b" * 64,
    )
    monkeypatch.setattr(cutover, "approved",
                        lambda args, pinned=None: (run, config, launch, "#!/usr/bin/env bash\n", {}))
    events = []
    monkeypatch.setattr(cutover, "hosts_map",
                        lambda nodes, fn: [fn(index, host) for index, host in enumerate(nodes)])

    def remote(host, operation, data):
        events.append((operation, host))
        rank = int(host[-1])
        if operation == "probe":
            return {"torchrun": {"pid": rank + 1}}
        if operation == "term":
            node = run / f"node-{rank}"
            node.mkdir()
            (node / "exit").write_text("1\n")
        if operation == "idle":
            return {"idle": True}
        return {}

    monkeypatch.setattr(cutover, "remote", remote)
    return args, training, telemetry, events


def test_cutover_refuses_to_interrupt_progress_after_checkpoint(scheduled_cutover):
    args, _, telemetry, events = scheduled_cutover
    telemetry.write_text('{"iteration":301}\n')

    with pytest.raises(RuntimeError, match="advanced to 301"):
        cutover.cutover(args)

    assert "term" not in [operation for operation, _ in events]
    state = json.loads((args.run / "checkpoint-cutover-0000300/state.json").read_text())
    assert state["phase"] == "blocked" and state["failure_phase"] == "waiting"


def test_cutover_waits_for_durable_state_and_reuses_run(scheduled_cutover, monkeypatch):
    args, training, telemetry, events = scheduled_cutover
    model = training / "checkpoints/iter_0000300"
    model.mkdir(parents=True)
    (model / ".metadata").write_bytes(b"synthetic DCP metadata")
    (model / "__0_0.distcp").write_bytes(b"synthetic DCP shard")
    states = training / "dataloader/iter_0000300/mp_rank_00"
    states.mkdir(parents=True)
    rank_states = {}
    for rank in range(56):
        rank_states[rank] = path = states / f"train_dataloader_dprank{rank:03d}.pt"
        path.write_text(str(rank))
    publish_completion(training, 300, model_directory=model, rank_states=rank_states, dp_size=56)
    (model.parent / "latest_checkpointed_iteration.txt").write_text("300\n")
    telemetry.write_text('{"iteration":300}\n')

    def detach(host, index, *, run, control, **kwargs):
        assert run == args.run
        events.append(("resume", host))
        if index == 6:
            (training / "run_config_resume_300.json").write_text("{}")
            (training / "native_config_resume_300.json").write_text('{"checkpoint":{"save_interval":100}}')
            telemetry.write_text('{"iteration":300}\n{"iteration":301}\n')

    monkeypatch.setattr(cutover, "detach", detach)
    cutover.cutover(args)

    operations = [operation for operation, _ in events]
    assert operations[:15] == ["port"] + ["probe"] * 14
    assert operations[15:29] == ["term"] * 7 + ["idle"] * 7
    assert operations[29:] == ["port"] + ["resume"] * 7
    state = json.loads((args.run / "checkpoint-cutover-0000300/state.json").read_text())
    assert state["phase"] == "resumed" and state["last_observed_step"] == 301
