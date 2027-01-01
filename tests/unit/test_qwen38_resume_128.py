import json
from pathlib import Path

from tools import qwen38_resume_128 as driver


def attempt(root, name="prod-128-a01"):
    run = root / name
    training = run / "training"
    (training / "telemetry").mkdir(parents=True)
    (training / "run_config.json").write_text("{}\n")
    launch = {
        "nodes": [f"worker-{rank}" for rank in range(16)], "address": "10.0.0.1",
        "port": 29556, "config": "/pinned/train.toml", "init": "/initial",
        "source_root": "/pinned/source", "python": "/usr/bin/python3",
        "pythonpath_prefix": "/runtime", "save": True,
    }
    (run / "launch.json").write_text(json.dumps(launch))
    (run / "start_node.sh").write_text(
        '#!/usr/bin/env bash\npython -m qwen_sft.train --config "$config" --init "$init" '
        '--out "$run/training"\n'
    )
    (root / "prod-128-current").write_text(str(run))
    return run


def test_resume_waits_for_first_checkpoint_without_stopping_training(tmp_path, monkeypatch, capsys):
    run = attempt(tmp_path)
    monkeypatch.setattr(driver, "checkpoint_for", lambda *_: (None, 1070))
    assert driver.resume(tmp_path, None, dry_run=True) == 0
    assert driver.resume(tmp_path, None, dry_run=False) == 3
    assert not (tmp_path / "prod-128-a02").exists()
    assert (tmp_path / "prod-128-current").read_text() == str(run)
    assert "WAITING_FOR_CHECKPOINT" in capsys.readouterr().out


def test_resume_creates_new_attempt_at_native_global_step(tmp_path, monkeypatch):
    old = attempt(tmp_path)
    training = old / "training"
    old_telemetry = training / "telemetry/steps.jsonl"
    old_contents = b'{"iteration": 101}\n{"iteration": 102'
    old_telemetry.write_bytes(old_contents)
    partial = training / "checkpoints/iter_0000150"
    partial.mkdir(parents=True)
    (partial / "shard").touch()

    monkeypatch.setattr(driver, "checkpoint_for", lambda *_: (100, 1070))
    monkeypatch.setattr(driver, "inspect_attempt", lambda *_: (10, {}))
    monkeypatch.setattr(driver, "stop_attempt", lambda *_: None)
    monkeypatch.setattr(driver, "choose_port", lambda *_: 29556)

    def dispatch(new, launch):
        assert launch["resume_from_step"] == 100
        assert Path(launch["training_root"]) == training
        assert '--resume "$init" --out "$init"' in (new / "start_node.sh").read_text()
        with old_telemetry.open("ab") as stream:
            stream.write(b'{"iteration": 101}\n')

    monkeypatch.setattr(driver, "dispatch", dispatch)
    monkeypatch.setattr(driver.subprocess, "run", lambda *args, **kwargs: type("Result", (), {"returncode": 0})())

    with old_telemetry.open("rb") as old_reader:
        assert driver.resume(tmp_path, None, dry_run=False) == 0
        assert old_reader.read() == old_contents
    new = tmp_path / "prod-128-a02"
    assert (tmp_path / "prod-128-current").read_text().strip() == str(new)
    assert (new / "training/telemetry/steps.jsonl").read_bytes() == b'{"iteration": 101}\n'
    assert (old / "telemetry-before-resume/steps.jsonl").read_bytes() == old_contents
    assert (new / "interrupted-checkpoint/checkpoints/iter_0000150/shard").is_file()
    assert not partial.exists()


def test_resume_refuses_to_interrupt_healthy_attempt(tmp_path, monkeypatch):
    old = attempt(tmp_path)
    monkeypatch.setattr(driver, "checkpoint_for", lambda *_: (100, 1070))
    monkeypatch.setattr(driver, "inspect_attempt", lambda *_: (0, {}))
    assert driver.resume(tmp_path, None, dry_run=False) == 3
    assert (tmp_path / "prod-128-current").read_text() == str(old)
    assert not (tmp_path / "prod-128-a02").exists()
