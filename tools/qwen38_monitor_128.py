"""Inspect an exact 16-node Qwen3.8 attempt without changing its state."""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .qwen38_checkpoint_cutover import HOST, ssh
else:
    from qwen38_checkpoint_cutover import HOST, ssh


STALE_SECONDS = 1800
FINAL_VISIBILITY_SECONDS = 30
NODE_COUNT = 16
RANKS_PER_NODE = 8
STATUSES = {0: "HEALTHY", 10: "UNHEALTHY", 20: "FINISHED", 30: "UNKNOWN"}

# This also runs on nodes whose system Python has no project dependencies.
PROCESS_PROBE = r"""
import json
import os
import sys
from pathlib import Path


def proc(pid):
    root = Path("/proc") / str(pid)
    try:
        stat = (root / "stat").read_text().rsplit(") ", 1)[1].split()
        argv = (root / "cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if stat[0] == "Z" or not argv:
        return None
    return dict(pid=pid, ppid=int(stat[1]), pgid=int(stat[2]), sid=int(stat[3]),
                birth=int(stat[19]), argv=argv.rstrip(b"\0").decode(errors="surrogateescape").split("\0"))


def environment(pid, keys):
    try:
        raw = (Path("/proc") / str(pid) / "environ").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return {}
    result = {}
    for entry in raw.split(b"\0"):
        key, sep, value = entry.partition(b"=")
        if sep and key in keys:
            result[key] = value
    return result


def children(pid):
    try:
        return [int(p) for p in (Path("/proc") / str(pid) / "task" / str(pid) / "children").read_text().split()]
    except (FileNotFoundError, ProcessLookupError):
        return []


def read_exit(node):
    try:
        with (node / "exit").open() as file:
            code = file.read().strip()
            written_at = os.fstat(file.fileno()).st_mtime
    except FileNotFoundError:
        return None, None
    if not code.isdecimal():
        raise ValueError("invalid node exit status")
    return code, written_at


def inspect(args):
    node = Path(args["attempt"]) / f"node-{args['index']}"
    code, exit_at = read_exit(node)
    try:
        pid = int((node / "supervisor.pid").read_text())
    except FileNotFoundError:
        pid = None
    supervisor = proc(pid) if pid is not None else None
    if supervisor and supervisor["argv"][1:] != args["supervisor_tail"]:
        supervisor = None
    if supervisor and supervisor["pid"] != supervisor["pgid"]:
        raise ValueError("unexpected training supervisor process group")
    if supervisor and supervisor["pid"] != supervisor["sid"]:
        raise ValueError("unexpected training supervisor session")

    marker = args["attempt"].encode() if args["resumed"] else None
    marker_key = b"QWEN_BENCH_ATTEMPT"

    def verify_marker(process):
        if marker is not None:
            if environment(process["pid"], {marker_key}).get(marker_key) != marker:
                raise ValueError("missing or mismatched training attempt marker")

    if supervisor:
        verify_marker(supervisor)

    def launchers(pids):
        matches = []
        for pid in pids:
            item = proc(pid)
            if item and item["argv"][1:] == args["launcher_tail"]:
                verify_marker(item)
                matches.append(item)
        if len(matches) > 1:
            raise ValueError("multiple matching torchrun launchers")
        return matches[0] if matches else None

    def matching_workers(pids):
        workers = []
        local_ranks = set()
        keys = {b"MASTER_ADDR", b"MASTER_PORT", b"GROUP_RANK", b"LOCAL_RANK", b"RANK", marker_key}
        for pid in pids:
            item = proc(pid)
            if not item or item["argv"][1:] != args["worker_tail"]:
                continue
            env = environment(pid, keys)
            if (env.get(b"MASTER_ADDR") != args["address"].encode()
                    or env.get(b"MASTER_PORT") != str(args["port"]).encode()
                    or env.get(b"GROUP_RANK") != str(args["index"]).encode()
                    or (marker is not None and env.get(marker_key) != marker)):
                continue
            # The probe may catch a rank disappearing between stat and environ.
            if item["pid"] != item["pgid"] or item["pid"] != item["sid"]:
                raise ValueError("unexpected torchrun worker process group or session")
            local_rank = int(env[b"LOCAL_RANK"])
            if (local_rank in local_ranks or not 0 <= local_rank < args["ranks_per_node"]
                    or int(env[b"RANK"]) != args["index"] * args["ranks_per_node"] + local_rank):
                raise ValueError("invalid or duplicate local training rank")
            local_ranks.add(local_rank)
            workers.append(item)
        return workers

    launcher = launchers(children(supervisor["pid"])) if supervisor else None
    if launcher and (launcher["pgid"] != supervisor["pid"] or launcher["sid"] != supervisor["pid"]):
        raise ValueError("unexpected torchrun launcher process group or session")
    workers = matching_workers(children(launcher["pid"])) if launcher else []
    if len(workers) != args["ranks_per_node"]:
        # A failed launcher can orphan exact matches. Rank, port and attempt
        # markers disambiguate them from other jobs with the same checkpoint path.
        pids = [int(p.name) for p in Path("/proc").iterdir() if p.name.isdecimal()]
        if launcher is None:
            launcher = launchers(pids)
        workers = matching_workers(pids)
    return dict(supervisor=supervisor, torchrun=launcher, workers=workers, exit=code, exit_at=exit_at)


if __name__ == "__main__":
    print(json.dumps(inspect(json.loads(sys.argv[1]))))
"""


def resume_policy_args(launch):
    """Build exactly the approved argv for this attempt, including inherited upgrades."""
    old, new = "resume_checkpoint_policy_from_code_sha", "resume_checkpoint_policy_to_code_sha"
    if old not in launch and new not in launch:
        return []
    if not all(isinstance(launch.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", launch[key])
               for key in (old, new)):
        raise ValueError("Expected two lowercase SHA-256 digests for the source upgrade")
    return ["--resume-checkpoint-policy-from-code-sha", launch[old],
            "--resume-checkpoint-policy-to-code-sha", launch[new]]


def probe_node(attempt, launch, index):
    """Return verified identities and the exit status from the node itself."""
    host = launch["nodes"][index]
    resumed = launch.get("resume_from_step", 0) > 0
    attempt = str(attempt)
    training = launch.get("training_root", f"{attempt}/training")
    initial = training if resumed else launch.get("local_checkpoint_cache") or launch["init"]
    config = launch["config"]
    address, port = launch["address"], launch["port"]
    nodes = len(launch["nodes"])
    tail = ["--config", config, "--resume" if resumed else "--init", initial, "--out", training]
    if resumed:
        tail.extend(resume_policy_args(launch))
    supervisor = [f"{attempt}/start_node.sh", attempt, config, initial, str(nodes), str(index), address, str(port)]
    launcher = [
        "-u", "-m", "torch.distributed.run", f"--nnodes={nodes}", f"--nproc-per-node={RANKS_PER_NODE}",
        f"--node-rank={index}", f"--master-addr={address}", f"--master-port={port}", "--max-restarts=0",
        "-m", "qwen_sft.train", *tail,
    ]
    args = dict(attempt=attempt, index=index, address=address, port=port, resumed=resumed,
                ranks_per_node=RANKS_PER_NODE, supervisor_tail=supervisor, launcher_tail=launcher,
                worker_tail=["-u", "-m", "qwen_sft.train", *tail])
    try:
        if not HOST.fullmatch(host):
            raise ValueError("invalid node hostname")
        result = json.loads(ssh(host, PROCESS_PROBE, ["python3", "-", json.dumps(args)], timeout=25))
        return dict(result, index=index, host=host)
    except (OSError, RuntimeError, ValueError) as error:
        return dict(index=index, host=host, supervisor=None, torchrun=None, workers=[], exit=None,
                    error=str(error))


def latest_step(path):
    """Use only committed JSONL lines, including when a writer died mid-line."""
    try:
        with path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            start = max(0, size - 65536)
            file.seek(start)
            if start:
                file.readline()
            lines = file.read(max(0, size - file.tell())).split(b"\n")
            row = next((line for line in reversed(lines[:-1]) if line.strip()), None)
            return (json.loads(row), os.fstat(file.fileno()).st_mtime) if row else (None, None)
    except FileNotFoundError:
        return None, None


def evaluate(states, iteration, age, start_age, horizon, *, final_complete=False,
             final_visibility_age=None, submission_failed=False):
    """Only a confirmed failure permits the separate restart controller."""
    errors = [f"node-{s['index']}: {s['error']}" for s in states if s.get("error")]
    if errors:
        return 30, errors

    exited = [s for s in states if s["exit"] is not None]
    failed = [f"node-{s['index']} exited with code {s['exit']}" for s in exited if s["exit"] != "0"]
    if failed:
        return 10, failed

    if len(exited) == len(states):
        if any(s["workers"] or s["torchrun"] for s in states) or horizon is None:
            return 30, ["clean exit records and current process or config state do not agree"]
        if final_complete and iteration == horizon:
            return 20, []
        if final_complete:
            return 30, ["final checkpoint exists but final telemetry could not be verified"]
        if final_visibility_age is not None and final_visibility_age <= FINAL_VISIBILITY_SECONDS:
            return 0, ["waiting for the final checkpoint completion marker"]
        return 10, [f"all nodes exited 0 without a completion marker for step {horizon}"]

    if (iteration is not None and iteration == horizon) or exited:
        if age is not None and age <= STALE_SECONDS:
            return 0, ["waiting for final checkpoint and node exits"]
        return 30, ["partial clean exit or final checkpoint progress could not be verified"]

    deficient = [
        f"node-{s['index']} has {len(s['workers'])}/{RANKS_PER_NODE} verified ranks"
        for s in states if len(s["workers"]) != RANKS_PER_NODE or not s["torchrun"] or not s["supervisor"]
    ]
    if iteration is None and start_age <= STALE_SECONDS and not (submission_failed and deficient):
        return 0, ["waiting for first telemetry"]
    if deficient:
        return 10, deficient
    if age is None or age > STALE_SECONDS:
        return 10, [f"no new telemetry for {int(age if age is not None else start_age)}s"]
    return 0, []


def inspect_attempt(attempt):
    """Fetch local progress and corroborate process state on all training nodes."""
    attempt = Path(attempt).resolve(strict=True)
    launch_path = attempt / "launch.json"
    launch = json.loads(launch_path.read_text())
    nodes = launch["nodes"]
    if len(nodes) != NODE_COUNT or len(set(nodes)) != NODE_COUNT:
        raise ValueError("expected 16 distinct training nodes")
    training = Path(launch.get("training_root", attempt / "training"))
    with ThreadPoolExecutor(max_workers=NODE_COUNT) as pool:
        states = list(pool.map(lambda index: probe_node(attempt, launch, index), range(NODE_COUNT)))
    row, mtime = latest_step(attempt / "training/telemetry/steps.jsonl")
    iteration = row["iteration"] if row is not None else None
    now = time.time()
    age = max(0.0, now - mtime) if mtime is not None else None
    start_age = max(0.0, now - launch.get("started_at", launch_path.stat().st_mtime))
    config_path = training / "run_config.json"
    try:
        config = json.loads(config_path.read_text())
    except FileNotFoundError:
        if iteration is not None:
            raise
        horizon = None
    else:
        horizon = config["settings"]["train"]["train_iters"]
        if type(horizon) is not int or horizon < 1:
            raise ValueError("invalid training horizon")
    if iteration is not None and (
        type(iteration) is not int or not launch.get("resume_from_step", 0) < iteration <= horizon
    ):
        raise ValueError("telemetry iteration outside this attempt's training horizon")
    completed = sorted(
        p.name for p in (training / "completed").glob("iteration-*.json") if p.is_file()
    )
    exit_times = [s["exit_at"] for s in states if s.get("exit_at") is not None]
    status, reasons = evaluate(
        states, iteration, age, start_age, horizon,
        final_complete=horizon is not None and f"iteration-{horizon:07d}.json" in completed,
        final_visibility_age=max(0.0, now - max(exit_times)) if exit_times else None,
        submission_failed=(attempt / "submission-error").is_file(),
    )
    return status, dict(attempt=attempt, launch=launch, training=training, states=states, row=row, age=age,
                        horizon=horizon, start_age=start_age, completed=completed, reasons=reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing prod-128-current")
    parser.add_argument("--run", type=Path, help="Inspect an explicit attempt instead of the pointer")
    args = parser.parse_args()
    try:
        attempt = args.run or Path((args.root / "prod-128-current").read_text().strip())
        status, report = inspect_attempt(attempt)
    except (OSError, KeyError, TypeError, ValueError) as error:
        print("STATUS=UNKNOWN")
        print(f"reason={error}")
        return 30

    states, row, age = report["states"], report["row"] or {}, report["age"]
    print(f"run={report['attempt']}")
    print(f"time={time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"STATUS={STATUSES[status]}")
    print(f"last_iteration={row.get('iteration', 'NA')}")
    if age is not None:
        print(f"telemetry_age_seconds={int(age)}")
    for name, key, digits in (("last_step_seconds", "mfu/step_seconds", 1), ("last_loss", "train/loss", 4)):
        if key in row:
            print(f"{name}={round(float(row[key]), digits)}")
    exited = sum(s["exit"] is not None for s in states)
    full = sum(len(s["workers"]) == RANKS_PER_NODE for s in states)
    print(f"nodes_total={len(states)} nodes_exited={exited} nodes_with_processes={full}")
    if report["completed"]:
        print(f"completed_checkpoints={','.join(report['completed'])}")
    for reason in report["reasons"]:
        print(f"{'detail' if status == 0 else 'problem'}={reason}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
