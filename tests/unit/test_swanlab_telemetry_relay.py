from contextlib import contextmanager
import json
import os
import sys
from types import SimpleNamespace

import pytest

from tools.swanlab_telemetry_relay import main


@pytest.mark.parametrize(
    ("attempt_name", "checkpoint_step", "online_args", "expected_mode", "expected_steps"),
    [
        ("prod-128-a01", 0, [], "never", [1, 2]),
        ("prod-128-a02", 100, [], "never", [101, 102]),
        ("prod-128-a02", 100, ["--resume-id", "abcd1234", "--after-step", "101"], "must", [102]),
    ],
)
def test_relay_uses_attempt_name_and_global_steps(
    tmp_path, monkeypatch, attempt_name, checkpoint_step, online_args, expected_mode, expected_steps,
):
    training = tmp_path / attempt_name / "training"
    telemetry = training / "telemetry"
    telemetry.mkdir(parents=True)
    launch = {"nodes": ["node0"]}
    if checkpoint_step:
        launch["resume_from_step"] = checkpoint_step
    (training.parent / "launch.json").write_text(json.dumps(launch))
    final_step = checkpoint_step + 2
    (training / "run_config.json").write_text(json.dumps({"settings": {"train": {"train_iters": final_step}}}))
    (telemetry / "steps.jsonl").write_text("".join(
        json.dumps({"iteration": step, "train/loss": 0.5}) + "\n"
        for step in range(checkpoint_step + 1, final_step + 1)
    ))

    init_args = {}
    log_steps = []

    @contextmanager
    def init(**kwargs):
        init_args.update(kwargs)
        assert "SWANLAB_RUN_ID" not in os.environ
        yield SimpleNamespace(url="test-run", log=lambda metrics, step: log_steps.append(step))

    monkeypatch.setenv("SWANLAB_API_KEY", "test-key")
    monkeypatch.setenv("SWANLAB_RUN_ID", "old-run-id")
    monkeypatch.setenv("SWANLAB_API_HOST", "https://api.test.invalid")
    monkeypatch.setenv("SWANLAB_WEB_HOST", "https://test.invalid")
    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(
        login=lambda **kwargs: True, init=init, Settings=lambda **kwargs: kwargs,
    ))
    monkeypatch.setattr(sys, "argv", [
        "swanlab_telemetry_relay", "--training", str(training), "--workspace", "team", "--project", "project",
        "--once", *online_args,
    ])

    main()

    assert init_args["name"] == attempt_name
    assert init_args["resume"] == expected_mode
    assert init_args["id"] == (online_args[1] if online_args else None)
    assert log_steps == expected_steps
