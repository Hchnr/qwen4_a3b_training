import hashlib
import json
import os
from pathlib import Path
import shlex

import pytest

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


def test_source_upgrade_is_paired_and_dry_run_does_not_publish(tmp_path, monkeypatch, capsys):
    run = attempt(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (run / "training/run_config.json").write_text(json.dumps({"code_sha256": "a" * 64}))
    with pytest.raises(ValueError, match="together"):
        driver.resume(tmp_path, run, True, source_root=source)
    with pytest.raises(ValueError, match="together"):
        driver.resume(tmp_path, run, True, code_sha256="b" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        driver.resume(tmp_path, run, True, source_root=source, code_sha256="b" * 63 + ";")
    monkeypatch.setattr(driver, "checkpoint_for", lambda *_: (600, 1070))
    assert driver.resume(tmp_path, run, True, source_root=source, code_sha256="b" * 64) == 0
    result = capsys.readouterr().out
    assert str(source) in result and "a" * 64 in result and "b" * 64 in result
    assert (tmp_path / "prod-128-current").read_text() == str(run)
    assert not (tmp_path / "prod-128-a02").exists()


def test_repeat_upgrades_preserve_original_digest_and_previous_argv(tmp_path, monkeypatch):
    current = attempt(tmp_path)
    training = current / "training"
    (training / "run_config.json").write_text(json.dumps({"code_sha256": "a" * 64}))
    (training / "telemetry/steps.jsonl").write_text('{"iteration": 600}\n')
    checks, stops, submitted = [], [], []

    def checkpoint(path, launch):
        assert path == training
        checks.append(launch.copy())
        return 600, 1070

    monkeypatch.setattr(driver, "checkpoint_for", checkpoint)
    monkeypatch.setattr(driver, "inspect_attempt", lambda *_: (10, {}))
    monkeypatch.setattr(driver, "stop_attempt", lambda path, launch: stops.append((path, launch.copy())))
    monkeypatch.setattr(driver, "choose_port", lambda launch: launch["port"] + 1)
    monkeypatch.setattr(driver, "dispatch", lambda path, launch: submitted.append((path, launch)))
    monkeypatch.setattr(driver.subprocess, "run", lambda *a, **kw: type("Result", (), {"returncode": 0})())
    for digest in ("b" * 64, None, "c" * 64, None):
        old = json.loads((current / "launch.json").read_text())
        os.utime(current / "launch.json", (1, 1))
        if digest is not None:
            source = tmp_path / digest
            source.mkdir()
            options = dict(source_root=source, code_sha256=digest)
        else:
            options = {}
            digest = old["resume_checkpoint_policy_to_code_sha"]
        assert driver.resume(tmp_path, current, False, **options) == 0
        assert stops[-1] == (current, old)
        assert json.loads((current / "launch.json").read_text()) == old
        current, new = submitted[-1]
        assert new == json.loads((current / "launch.json").read_text())
        assert new["source_root"] == str(tmp_path / digest)
        assert new["resume_checkpoint_policy_from_code_sha"] == "a" * 64
        assert new["resume_checkpoint_policy_to_code_sha"] == digest
        assert [check["source_root"] for check in checks[-2:]] == [new["source_root"]] * 2
        assert shlex.split((current / "start_node.sh").read_text())[-6:] == [
            "--out", "$init", "--resume-checkpoint-policy-from-code-sha", "a" * 64,
            "--resume-checkpoint-policy-to-code-sha", digest,
        ]


def test_checkpoint_verifies_both_source_digests_topology_config_and_revision(tmp_path):
    training = tmp_path / "training"
    training.mkdir()
    source = tmp_path / "new-source"
    package = source / "qwen_sft"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "assets.py").write_text('MEGATRON_REVISION = "pinned"\n')
    (package / "config.py").write_text(
        'from types import SimpleNamespace as NS\n'
        'def load_run_settings(config):\n'
        '    return NS(fingerprint=config, train=NS(train_iters=1070))\n'
    )
    (package / "checkpoint.py").write_text(
        'from types import SimpleNamespace as NS\n'
        'def load_completion(path, *, expected_dp_size):\n'
        '    assert expected_dp_size == 128\n'
        '    return NS(iteration=600, model_directory=path / "dcp")\n'
    )
    files = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(package.glob("*.py"))]
    digest = hashlib.sha256(json.dumps(files).encode()).hexdigest()
    launch = dict(source_root=str(source), config="fixed",
                  resume_checkpoint_policy_from_code_sha="a" * 64, resume_checkpoint_policy_to_code_sha=digest)
    snapshot = dict(world_size=128, config_sha256="fixed", code_sha256="a" * 64, megatron_revision="pinned")
    manifest = training / "run_config.json"
    manifest.write_text(json.dumps(snapshot))
    assert driver.checkpoint_for(training, launch) == (None, 1070)
    (training / "completed").mkdir()
    (training / "completed/iteration-0000600.json").touch()
    (training / "dcp").mkdir()
    with pytest.raises(RuntimeError, match="DCP"):
        driver.checkpoint_for(training, launch)
    for suffix in ("train_state.pt", ".metadata"):
        (training / "dcp" / suffix).touch()
    assert driver.checkpoint_for(training, launch) == (600, 1070)
    with pytest.raises(RuntimeError, match="digest"):
        driver.checkpoint_for(training, dict(source_root=str(source), config="fixed"))
    for key, value in (("world_size", 64), ("config_sha256", "other"),
                       ("code_sha256", "c" * 64), ("megatron_revision", "other")):
        manifest.write_text(json.dumps({**snapshot, key: value}))
        with pytest.raises(RuntimeError):
            driver.checkpoint_for(training, launch)
    manifest.write_text(json.dumps(snapshot))
    (package / "assets.py").write_text('MEGATRON_REVISION = "other"\n')
    with pytest.raises(RuntimeError, match="digest"):
        driver.checkpoint_for(training, launch)
