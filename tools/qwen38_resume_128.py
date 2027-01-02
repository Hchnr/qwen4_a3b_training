"""Resume the monitored 128-GPU Qwen3.8 run from a committed checkpoint."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from .qwen38_monitor_128 import inspect_attempt, probe_node, resume_policy_args

ATTEMPT = re.compile(r"prod-128-a([0-9]+)\Z")
HOST = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\Z")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6"]
SIGNAL_SCRIPT = r"""
import json, os, signal, sys
from pathlib import Path

targets, signum = json.loads(sys.argv[1])
for target in targets:
    pid = target["pid"]
    base = Path("/proc") / str(pid)
    try:
        with_fd = os.pidfd_open(pid)
    except ProcessLookupError:
        continue
    try:
        try:
            stat = (base / "stat").read_text().rsplit(") ", 1)[1].split()
            argv = (base / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
        except FileNotFoundError:
            continue
        if (stat[0] == "Z" or int(stat[19]) != target["birth"]
                or int(stat[2]) != target["pgid"] or int(stat[3]) != target["sid"]
                or argv != target["argv"]):
            continue
        try:
            signal.pidfd_send_signal(with_fd, signum)
        except ProcessLookupError:
            pass
    finally:
        os.close(with_fd)
"""
GPU_SCRIPT = r"""
import subprocess
used = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True
).splitlines()
apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
).strip()
print(int(len(used) == 8 and not apps and not any(
    int(value) for row in used for value in row.split(",")
)))
"""


def atomic_text(filename, contents):
    temporary = filename.with_name(f".{filename.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, filename)
        fd = os.open(filename.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def ssh(host, arguments, *, script=None, timeout=25):
    return subprocess.run(
        [*SSH, host, shlex.join(arguments)], input=script, text=True, capture_output=True,
        timeout=timeout, check=True,
    ).stdout.strip()


def checkpoint_for(training, launch):
    source = Path(launch["source_root"]).resolve(strict=True)
    snapshot = json.loads((training / "run_config.json").read_text())
    resume_policy_args(launch)
    original = snapshot["code_sha256"]
    if launch.get("resume_checkpoint_policy_from_code_sha", original) != original:
        raise RuntimeError("The approved original source does not match the checkpoint snapshot")
    approved = launch.get("resume_checkpoint_policy_to_code_sha", original)
    files = []
    for path in sorted((source / "qwen_sft").rglob("*.py")):
        with path.open("rb") as stream:
            files.append((str(path.relative_to(source / "qwen_sft")),
                          hashlib.file_digest(stream, "sha256").hexdigest()))
    if not files or hashlib.sha256(json.dumps(files).encode()).hexdigest() != approved:
        raise RuntimeError("The pinned training source does not match the approved digest")
    # The controller may inspect more than one source tree in the same process.
    def training_modules():
        return [name for name in sys.modules if name == "qwen_sft" or name.startswith("qwen_sft.")]

    previous_modules = {name: sys.modules.pop(name) for name in training_modules()}
    sys.path.insert(0, str(source))
    try:
        from qwen_sft.assets import MEGATRON_REVISION
        from qwen_sft.checkpoint import load_completion
        from qwen_sft.config import load_run_settings

        settings = load_run_settings(launch["config"])
        if snapshot.get("megatron_revision") != MEGATRON_REVISION:
            raise RuntimeError("The pinned Megatron revision differs from the original snapshot")
        if snapshot["world_size"] != 128 or settings.fingerprint != snapshot["config_sha256"]:
            raise RuntimeError("The resume topology or configuration does not match the original snapshot")
        if not any((training / "completed").glob("iteration-*.json")):
            return None, settings.train.train_iters
        completion = load_completion(training, expected_dp_size=128)
        native_state = completion.model_directory / "train_state.pt"
        if not native_state.is_file() or not (completion.model_directory / ".metadata").is_file():
            raise RuntimeError("The completed checkpoint lacks native DCP model or training state")
        return completion.iteration, settings.train.train_iters
    finally:
        sys.path.pop(0)
        for name in training_modules():
            del sys.modules[name]
        sys.modules.update(previous_modules)


def attempt_dirs(root):
    return sorted((int(match[1]), path) for path in root.iterdir()
                  if (match := ATTEMPT.fullmatch(path.name)) and path.is_dir())


def inspect_nodes(attempt, launch):
    with ThreadPoolExecutor(max_workers=16) as pool:
        states = list(pool.map(lambda index: probe_node(attempt, launch, index), range(len(launch["nodes"]))))
    if any(state.get("error") for state in states):
        errors = [(state["host"], state["error"]) for state in states if state.get("error")]
        raise RuntimeError(f"Could not verify training process identity on all nodes: {errors}")
    return states


def targets(state):
    return [process for process in (state["torchrun"], *state["workers"]) if process is not None]


def stop_attempt(attempt, launch):
    initial = inspect_nodes(attempt, launch)

    def send(state, signum):
        identities = targets(state)
        if identities:
            ssh(state["host"], ["/usr/bin/python3", "-", json.dumps([identities, signum])],
                script=SIGNAL_SCRIPT)

    def poll(state):
        host = state["host"]
        updated = probe_node(attempt, launch, state["index"])
        if updated.get("error"):
            raise RuntimeError(f"Could not verify process exit on {host}: {updated['error']}")
        if targets(updated) or updated["supervisor"] is not None:
            return False
        return ssh(host, ["/usr/bin/python3", "-"], script=GPU_SCRIPT) == "1"

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda state: send(state, 15), initial))
        for delay, escalate in ((45, True), (90, False)):
            deadline = time.monotonic() + delay
            while True:
                if all(list(pool.map(poll, initial))):
                    return
                if time.monotonic() >= deadline:
                    break
                time.sleep(4)
            if escalate:
                # The original process identities remain the only eligible signal targets.
                list(pool.map(lambda state: send(state, 9), initial))
    raise RuntimeError("The previous attempt has not released all processes and GPUs")


def choose_port(launch):
    check = ("import socket, sys; "
             "s=socket.socket(); s.bind(('0.0.0.0', int(sys.argv[1])))")
    for offset in range(5):
        port = int(launch["port"]) + offset
        if port > 65535:
            break
        try:
            ssh(launch["nodes"][0], ["/usr/bin/python3", "-c", check, str(port)])
            return port
        except subprocess.CalledProcessError as exc:
            if "Address already in use" not in exc.stderr:
                raise
    raise RuntimeError("No rendezvous port is available on the original leader")


def node_script(training, launch=None):
    original = (training.parent / "start_node.sh").read_text()
    old = '--init "$init"'
    previous_out = '--out "$run/training"'
    if original.count(old) != 1 or original.count(previous_out) != 1:
        raise RuntimeError("The original node launcher does not have the expected argument interface")
    extra = resume_policy_args(launch or {})
    output = '--out "$init"' + (" " + shlex.join(extra) if extra else "")
    return original.replace(old, '--resume "$init"').replace(previous_out, output)


def route_telemetry(training, new_training, previous):
    canonical = training / "telemetry/steps.jsonl"
    if canonical.is_symlink():
        current = canonical.resolve(strict=True)
        owner = current.parents[2]
        if (owner.parent != previous.parent or not ATTEMPT.fullmatch(owner.name)
                or current != owner / "training/telemetry/steps.jsonl"):
            raise RuntimeError("The canonical telemetry is outside the monitored attempt directory")
        owner_launch = json.loads((owner / "launch.json").read_text())
        if owner_launch.get("training_root") != str(training):
            raise RuntimeError("The canonical telemetry does not belong to this checkpoint lineage")
    elif canonical.exists():
        if not canonical.is_file() or previous != training.parent:
            raise RuntimeError("Unexpected canonical telemetry file")
        archive = previous / "telemetry-before-resume/steps.jsonl"
        archive.parent.mkdir(exist_ok=True)
        if archive.exists():
            if not os.path.samefile(canonical, archive):
                raise RuntimeError("The original telemetry archive is already occupied")
        else:
            os.link(canonical, archive)
    target = new_training / "telemetry/steps.jsonl"
    target.parent.mkdir()
    target.touch(exist_ok=False)
    canonical.parent.mkdir(exist_ok=True)
    staged = canonical.with_name(f".steps.{os.getpid()}.tmp")
    try:
        staged.symlink_to(os.path.relpath(target, canonical.parent))
        os.replace(staged, canonical)
    finally:
        staged.unlink(missing_ok=True)


def preserve_interrupted_saves(training, attempt, step):
    for name in ("checkpoints", "dataloader"):
        for candidate in (training / name).glob("iter_*"):
            match = re.fullmatch(r"iter_(\d+)", candidate.name)
            if not match or int(match[1]) <= step:
                continue
            if candidate.is_symlink() or not candidate.is_dir():
                raise RuntimeError(f"Unexpected incomplete checkpoint artifact: {candidate}")
            dest = attempt / "interrupted-checkpoint" / name / candidate.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            candidate.rename(dest)


def dispatch(attempt, launch):
    def start(item):
        index, host = item
        arguments = [
            "env", "QWEN_BENCH_SAVE=1", f"QWEN_BENCH_ATTEMPT={attempt}",
            f"QWEN_BENCH_SOURCE_ROOT={launch['source_root']}", f"QWEN_BENCH_PYTHON={launch['python']}",
            f"QWEN_BENCH_MODULE_PREFIX={launch['pythonpath_prefix']}",
            str(attempt / "start_node.sh"), str(attempt), launch["config"], launch["training_root"],
            str(len(launch["nodes"])), str(index), launch["address"], str(launch["port"]),
        ]
        log = shlex.quote(str(attempt / f"node-{index}.launch.log"))
        ssh(host, ["bash", "-c", f"nohup setsid {shlex.join(arguments)} > {log} 2>&1 </dev/null &"])
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(start, enumerate(launch["nodes"])))


def resume(root, requested, dry_run, *, source_root=None, code_sha256=None):
    if (source_root is None) != (code_sha256 is None):
        raise ValueError("--source-root and --code-sha256 must be supplied together")
    pointer = root / "prod-128-current"
    active = Path(pointer.read_text().strip()).resolve(strict=True)
    previous = (requested or active).resolve(strict=True)
    if previous != active or previous.parent != root or not ATTEMPT.fullmatch(previous.name):
        raise RuntimeError("The requested attempt is no longer the active monitored run")
    launch = json.loads((previous / "launch.json").read_text())
    hosts = launch["nodes"]
    if (len(hosts) != 16 or len(set(hosts)) != 16 or not all(HOST.fullmatch(host) for host in hosts)
            or launch.get("save") is not True or not launch.get("python") or not launch.get("pythonpath_prefix")):
        raise RuntimeError("Expected the original 16 production nodes and explicit training runtime")
    training = Path(launch.get("training_root") or previous / "training").resolve(strict=True)
    if (training.name != "training" or training.parent.parent != root
            or not ATTEMPT.fullmatch(training.parent.name)):
        raise RuntimeError("The training directory is outside the monitored checkpoint lineage")
    # Never use the replacement argv to inspect or signal the previous attempt.
    replacement = launch.copy()
    resume_policy_args(launch)
    if source_root is not None:
        snapshot = json.loads((training / "run_config.json").read_text())
        replacement["source_root"] = str(Path(source_root).resolve(strict=True))
        replacement.setdefault("resume_checkpoint_policy_from_code_sha", snapshot["code_sha256"])
        replacement["resume_checkpoint_policy_to_code_sha"] = code_sha256
    policy = resume_policy_args(replacement)
    step, horizon = checkpoint_for(training, replacement)
    if step is None:
        print("WAITING_FOR_CHECKPOINT: no committed checkpoint; a restart would lose progress")
        return 0 if dry_run else 3
    if step >= horizon:
        print(f"FINISHED: the completed checkpoint is already at the training horizon ({step})")
        return 20
    attempts = attempt_dirs(root)
    attempt = root / f"prod-128-a{attempts[-1][0]+1:02d}"
    if dry_run:
        print(f"DRY RUN: {previous} -> {attempt}, checkpoint {step}, first global step {step + 1}")
        if policy:
            print(f"Approved source {replacement['source_root']} {shlex.join(policy)}")
        return 0
    recent = [path for _, path in attempts if (path / "launch.json").exists()
              and time.time() - (path / "launch.json").stat().st_mtime < 3600]
    if len(recent) >= 3:
        print(f"Crash-loop guard: {len(recent)} launch attempts in the last hour")
        return 2
    status, _ = inspect_attempt(previous)
    if status != 10:
        print(f"Resume skipped: previous attempt has monitor status {status}")
        return 20 if status == 20 else 3

    stop_attempt(previous, launch)
    port = choose_port(launch)
    with (training / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A checkpoint can finish during shutdown. Select the now stable boundary.
        step, horizon = checkpoint_for(training, replacement)
        if step is None or step >= horizon:
            raise RuntimeError("No incomplete training horizon remains at the checkpoint boundary")
        script = node_script(training, replacement)
        attempt.mkdir()
        local_training = attempt / "training"
        local_training.mkdir()
        atomic_text(local_training / "run_config.json", (training / "run_config.json").read_text())
        (attempt / "start_node.sh").write_text(script)
        (attempt / "start_node.sh").chmod(0o700)
        new_launch = {**replacement, "port": port, "training_root": str(training), "previous_attempt": str(previous),
                      "resume_from_step": step, "started_at": time.time()}
        atomic_text(attempt / "launch.json", json.dumps(new_launch, indent=2) + "\n")
        preserve_interrupted_saves(training, attempt, step)
        route_telemetry(training, local_training, previous)
        atomic_text(pointer, str(attempt) + "\n")

    try:
        dispatch(attempt, new_launch)
    except Exception as exc:
        atomic_text(attempt / "submission-error", str(exc) + "\n")
        raise
    with (root / "prod-128-restarts.jsonl").open("a") as history:
        history.write(json.dumps({"time": time.time(), "old_run": str(previous), "new_run": str(attempt),
                                  "resume_from_step": step, "first_step": step + 1}) + "\n")
    relay = subprocess.run([sys.executable, str(root / "start_128_online.py"), str(attempt)], check=False)
    if relay.returncode:
        print(f"Training submitted; SwanLab relay launcher returned {relay.returncode}", file=sys.stderr)
    print(f"RESUME_SUBMITTED: {attempt} checkpoint={step} first_step={step+1}")
    return 0


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--source-root", type=Path, help="Explicit replacement directory containing qwen_sft")
    parser.add_argument("--code-sha256", help="Approved SHA-256 of the replacement Python source manifest")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.source_root is None) != (args.code_sha256 is None):
        parser.error("--source-root and --code-sha256 must be supplied together")
    upgrade = dict(source_root=args.source_root, code_sha256=args.code_sha256)
    root = args.root.resolve(strict=True)
    try:
        if args.dry_run:
            return resume(root, args.run, dry_run=True, **upgrade)
        with (root / "prod-128-restart.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return resume(root, args.run, dry_run=False, **upgrade)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Resume blocked: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
