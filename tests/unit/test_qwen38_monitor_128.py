import json
from pathlib import Path

from tools import qwen38_monitor_128 as monitor


def state(index, *, rank_count=8, exit_code=None, **extra):
    return dict(index=index, workers=[{}] * rank_count, exit=exit_code,
                supervisor={"pid": 1} if rank_count else None,
                torchrun={"pid": 2} if rank_count else None, **extra)


def test_startup_without_telemetry_is_healthy_but_remote_failure_is_unknown():
    states = [state(index, rank_count=0) for index in range(16)]
    assert monitor.evaluate(states, None, None, 600, None)[0] == 0
    assert monitor.evaluate(states, None, None, 600, None, submission_failed=True)[0] == 10
    assert monitor.evaluate(states, None, None, 1801, None)[0] == 10
    states[3]["error"] = "SSH operation timed out"
    assert monitor.evaluate(states, None, None, 1801, None)[0] == 30


def test_unhealthy_only_after_stale_telemetry_or_confirmed_missing_ranks():
    states = [state(index) for index in range(16)]
    assert monitor.evaluate(states, 101, 1800, 1200, 1070)[0] == 0
    assert monitor.evaluate(states, 101, 1801, 1200, 1070)[0] == 10
    states[3] = state(3, rank_count=7)
    assert monitor.evaluate(states, 101, 4, 1200, 1070)[0] == 10
    states[3]["exit"] = "137"
    assert monitor.evaluate(states, 101, 4, 1200, 1070)[0] == 10


def test_final_checkpoint_save_is_not_reported_as_failure():
    states = [state(index) for index in range(16)]
    assert monitor.evaluate(states, 1070, 101, 10000, 1070)[0] == 0
    states[0] = state(0, rank_count=0, exit_code="0")
    assert monitor.evaluate(states, 1070, 110, 10000, 1070)[0] == 0
    assert monitor.evaluate(states, 1070, 1801, 10000, 1070)[0] == 30
    states = [state(index, rank_count=0, exit_code="0") for index in range(16)]
    assert monitor.evaluate(states, 1070, 2000, 10000, 1070, final_complete=True)[0] == 20
    assert monitor.evaluate(states, 1069, 2000, 10000, 1070, final_complete=True)[0] == 30
    assert monitor.evaluate(states, 1070, 2000, 10000, 1070, final_visibility_age=29)[0] == 0
    assert monitor.evaluate(states, 1070, 2000, 10000, 1070, final_visibility_age=31)[0] == 10
    assert monitor.evaluate(states, 1030, 2000, 10000, 1070)[0] == 10


def test_latest_step_ignores_truncated_trailing_record(tmp_path):
    path = tmp_path / "steps.jsonl"
    assert monitor.latest_step(path) == (None, None)
    path.write_bytes(b'{"iteration":101}\n{"iteration":102')
    row, mtime = monitor.latest_step(path)
    assert row == {"iteration": 101}
    assert mtime == path.stat().st_mtime


def test_resumed_monitor_uses_canonical_completion_and_configured_horizon(tmp_path, monkeypatch):
    attempt = tmp_path / "prod-128-a02"
    canonical = tmp_path / "prod-128-a01" / "training"
    actual = canonical / "completed"
    actual.mkdir(parents=True)
    (canonical / "run_config.json").write_text('{"settings":{"train":{"train_iters":2140}}}')
    telemetry = attempt / "training" / "telemetry" / "steps.jsonl"
    telemetry.parent.mkdir(parents=True)
    telemetry.write_text('{"iteration":2140}\n')
    (attempt / "launch.json").write_text(json.dumps({
        "nodes": [f"worker-{i}" for i in range(16)],
        "resume_from_step": 100,
        "training_root": str(canonical),
    }))
    monkeypatch.setattr(
        monitor, "probe_node", lambda attempt, launch, index: state(index, rank_count=0, exit_code="0"),
    )
    marker = "iteration-0002140.json"
    wrong = attempt / "training" / "completed"
    wrong.mkdir()
    (wrong / marker).touch()
    assert monitor.inspect_attempt(attempt)[0] == 10
    (actual / marker).touch()
    assert monitor.inspect_attempt(attempt)[0] == 20


def test_probe_accepts_only_orphan_of_the_same_attempt(tmp_path):
    namespace = {"__name__": "remote_test"}
    exec(monitor.PROCESS_PROBE, namespace)
    attempt = tmp_path / "new-attempt"
    (attempt / "node-0").mkdir(parents=True)
    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()
    for pid in (201, 202, 203):
        (fake_proc / str(pid)).mkdir()

    args = dict(attempt=str(attempt), index=0, address="192.0.2.40", port=29557,
                resumed=True, ranks_per_node=8, supervisor_tail=["supervisor"],
                launcher_tail=["launcher"], worker_tail=["worker"])
    processes = {
        pid: dict(pid=pid, ppid=1, pgid=pid, sid=pid, birth=pid + 1000, argv=["python3", "worker"])
        for pid in (201, 202, 203)
    }
    env = {b"MASTER_ADDR": b"192.0.2.40", b"MASTER_PORT": b"29557",
           b"GROUP_RANK": b"0", b"LOCAL_RANK": b"0", b"RANK": b"0"}
    environments = {
        201: env | {b"QWEN_BENCH_ATTEMPT": str(attempt).encode()},
        202: env | {b"QWEN_BENCH_ATTEMPT": b"/expired-attempt"},
        203: env | {b"QWEN_BENCH_ATTEMPT": str(attempt).encode(), b"MASTER_PORT": b"29558"},
    }
    namespace.update(
        proc=processes.get,
        Path=lambda value: fake_proc if value == "/proc" else Path(value),
        environment=lambda pid, keys: environments[pid],
    )
    observed = namespace["inspect"](args)
    assert observed["workers"] == [processes[201]]
    assert observed["supervisor"] is None and observed["torchrun"] is None
