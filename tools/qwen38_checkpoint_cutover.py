"""Wait for a durable checkpoint, then move a detached Qwen3.8 job to a new save policy."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HASH = re.compile(r"[0-9a-f]{64}\Z")
HOST = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\Z")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]


class SSHTransportError(RuntimeError):
    """The remote command could not be reached or its response was interrupted."""


REMOTE = r"""
import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path


def proc(pid):
    path = Path("/proc") / str(pid)
    try:
        fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
        raw = (path / "cmdline").read_bytes()
    except FileNotFoundError:
        return None
    if not raw or fields[0] == "Z":
        return None
    return dict(pid=pid, ppid=int(fields[1]), pgid=int(fields[2]), sid=int(fields[3]),
                birth=int(fields[19]), argv=raw.rstrip(b"\0").decode().split("\0"))


def children(pid):
    path = Path(f"/proc/{pid}/task/{pid}/children")
    return [p for child in path.read_text().split() if (p := proc(int(child))) is not None]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def identity(args):
    root = Path(args["run"])
    pid = int((root / f"node-{args['rank']}/supervisor.pid").read_text())
    supervisor = proc(pid)
    require(supervisor and supervisor["pgid"] == supervisor["sid"] == pid, "supervisor identity")
    require(supervisor["argv"][1:] == [
        str(root / "start_node.sh"), str(root), args["config"], args["init"],
        str(args["nodes"]), str(args["rank"]), args["address"], str(args["port"]),
    ], "supervisor argv")
    torchrun, = children(pid)
    require(torchrun["ppid"] == torchrun["pgid"] == torchrun["sid"] == pid, "torchrun process group")
    train_tail = ["--config", args["config"], "--init", args["init"], "--out", str(root / "training")]
    require(torchrun["argv"][1:] == [
        "-u", "-m", "torch.distributed.run", f"--nnodes={args['nodes']}", "--nproc-per-node=8",
        f"--node-rank={args['rank']}", f"--master-addr={args['address']}",
        f"--master-port={args['port']}", "--max-restarts=0", "-m", "qwen_sft.train", *train_tail,
    ], "torchrun argv")
    workers = sorted(children(torchrun["pid"]), key=lambda p: p["pid"])
    require(len(workers) == 8, "expected eight original ranks")
    require(all(
        p["ppid"] == torchrun["pid"] and p["pid"] == p["pgid"] == p["sid"]
        and p["argv"][1:] == ["-u", "-m", "qwen_sft.train", *train_tail] for p in workers
    ), "original rank identity")
    return dict(supervisor=supervisor, torchrun=torchrun, workers=workers)


op, raw = sys.argv[1:]
data = json.loads(raw)
if op == "probe":
    print(json.dumps(identity(data)))
elif op == "term":
    verified = data["verified"]["torchrun"]
    current = proc(verified["pid"])
    if current is None or current["birth"] != verified["birth"]:
        # Peers can drain this launcher before its own signal arrives.
        print(json.dumps({"signaled": None}))
    else:
        require(current == verified, "torchrun identity changed before TERM")
        receipt = Path(data["receipt"])
        try:
            fd = os.open(receipt, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            print(json.dumps({"signaled": None}))
        else:
            with os.fdopen(fd, "w") as stream:
                stream.write(str(current["pid"]) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.kill(current["pid"], signal.SIGTERM)
            except ProcessLookupError:
                print(json.dumps({"signaled": None}))
            else:
                print(json.dumps({"signaled": current["pid"]}))
elif op == "idle":
    pids = [data["supervisor"], data["torchrun"], *data["workers"]]
    present = [p["pid"] for p in pids if (q := proc(p["pid"])) is not None and q["birth"] == p["birth"]]
    gpu_used = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    print(json.dumps({"idle": not present and len(gpu_used) == 8
                      and not any(int(x) for x in gpu_used) and not apps, "present": present}))
elif op == "port":
    with socket.socket() as sock:
        sock.bind(("0.0.0.0", data["port"]))
    print("{}")
else:
    raise RuntimeError("invalid checkpoint cutover operation")
"""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_digest(source_root):
    src = source_root / "qwen_sft"
    listing = [(str(path.relative_to(src)), digest(path)) for path in sorted(src.rglob("*.py"))]
    return hashlib.sha256(json.dumps(listing).encode()).hexdigest()


def native_node_script(original):
    pairs = (
        ('node="$run/node-$rank"', 'node="${QWEN_CUTOVER_LAUNCH_DIR:?}/node-$rank"'),
        ('RUN CONFIG INIT NODES RANK MASTER PORT', 'RUN CONFIG OLD_CODE_SHA NODES RANK MASTER PORT'),
        ('init=$3', 'old_code_sha=$3'),
        ('$repo/src:$megatron', '${QWEN_CUTOVER_SOURCE_ROOT:?}:$megatron'),
        ('    git -C "$repo" rev-parse HEAD',
         '    printf "frozen source SHA-256 %s\\n" "${QWEN_CUTOVER_NEW_CODE_SHA:?}"'),
        ('--init "$init"', '--resume "$run/training" '
         '--resume-checkpoint-policy-from-code-sha "$old_code_sha" '
         '--resume-checkpoint-policy-to-code-sha "${QWEN_CUTOVER_NEW_CODE_SHA:?}"'),
    )
    for old, new in pairs:
        require(original.count(old) == 1, f"unrecognized original launcher layout near {old!r}")
        original = original.replace(old, new)
    return original


def read_telemetry(path):
    if not path.exists():
        return []
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def latest_iteration(path):
    return max((row["iteration"] for row in read_telemetry(path)), default=0)


def approved(args, pinned=None):
    from qwen_sft.config import load_run_settings

    run = args.run.resolve(strict=True)
    resume = args.resume_config.resolve(strict=True)
    launch_file, snapshot_file, template_file = (
        run / "launch.json", run / "training/run_config.json", run / "start_node.sh",
    )
    fingerprints = {str(path.relative_to(run)): digest(path) for path in (
        launch_file, snapshot_file, template_file,
    )}
    require(pinned is None or fingerprints == pinned, "original run inputs changed after cutover approval")
    launch = json.loads(launch_file.read_bytes())
    nodes = launch["nodes"]
    require(len(nodes) == len(set(nodes)) == 7 and all(HOST.fullmatch(node) for node in nodes),
            "expected seven distinct original hosts")
    require(launch["save"] is True and launch["python"] and launch["pythonpath_prefix"],
            "expected a production launch with an explicit runtime and saving enabled")
    require(1 <= args.port <= 65535 and args.port != launch["port"], "choose a new rendezvous port")
    snapshot = json.loads(snapshot_file.read_bytes())
    require(snapshot["code_sha256"] == args.old_code_sha and snapshot["world_size"] == 56,
            "original run snapshot differs from the approved source or topology")
    require(source_digest(args.source_root) == args.new_code_sha, "frozen source differs from the approved source")
    settings = load_run_settings(resume)
    require(settings.fingerprint == args.resume_config_sha, "resolved resume configuration hash changed")
    previous_settings = snapshot["settings"]
    initial_interval = previous_settings["train"]["save_interval"]
    next_settings = json.loads(json.dumps(settings.snapshot_dict()))
    for key in ("save_interval", "checkpoint_keep_last", "checkpoint_keep_every"):
        previous_settings["train"].pop(key, None)
        next_settings["train"].pop(key, None)
    require(previous_settings == next_settings, "resume settings differ beyond the approved save policy")
    require(settings.train.save_interval == 100 and settings.train.checkpoint_keep_last == 3
            and settings.train.checkpoint_keep_every == 1000 and args.checkpoint_step % 100 == 0,
            "resume configuration must save every 100 steps and keep three rolling saves plus 1000-step saves")
    require(initial_interval == args.checkpoint_step,
            "cutover must wait for the first scheduled durable save")
    return run, resume, launch, native_node_script(template_file.read_text()), fingerprints


def ssh(host, script, arguments, *, timeout=20):
    try:
        completed = subprocess.run(
            [*SSH, host, shlex.join(arguments)], input=script, text=True, capture_output=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise SSHTransportError(f"{host}: SSH operation timed out") from exc
    if completed.returncode:
        detail = completed.stderr.strip().splitlines()
        error_type = SSHTransportError if completed.returncode == 255 else RuntimeError
        raise error_type(f"{host}: {detail[-1] if detail else completed.returncode}")
    return completed.stdout


def remote(host, op, arguments):
    for attempt in range(3):
        try:
            return json.loads(ssh(host, REMOTE, ["python3", "-", op, json.dumps(arguments)]))
        except SSHTransportError:
            if attempt == 2:
                raise
            time.sleep(3)


def hosts_map(nodes, operation):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        pending = [pool.submit(operation, index, node) for index, node in enumerate(nodes)]
        return [job.result() for job in pending]


def publish(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def wait_until(timeout, check, reason, *, interval=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(interval)
    raise RuntimeError(reason)


def verify_native_train_state(completion):
    saved = completion.model_directory / "train_state.pt"
    latest = completion.model_directory.parent / "latest_train_state.pt"
    if saved.exists() or latest.exists():
        require(saved.is_file() and latest.is_file() and digest(saved) == digest(latest),
                "native latest train state differs from the completed checkpoint")


def detach(host, node, *, run, resume, launch, args, control, script):
    command = [
        "nohup", "setsid", "env", "QWEN_BENCH_SAVE=1",
        f"QWEN_BENCH_PYTHON={launch['python']}",
        f"QWEN_BENCH_MODULE_PREFIX={launch['pythonpath_prefix']}",
        f"QWEN_CUTOVER_LAUNCH_DIR={control}",
        f"QWEN_CUTOVER_NEW_CODE_SHA={args.new_code_sha}",
        f"QWEN_CUTOVER_SOURCE_ROOT={args.source_root}",
        str(script), str(run), str(resume), args.old_code_sha, str(len(launch["nodes"])),
        str(node), launch["address"], str(args.port),
    ]
    log = control / f"node-{node}.launch.log"
    ssh(host, f"{shlex.join(command)} > {shlex.quote(str(log))} 2>&1 < /dev/null &\n", ["bash", "-s"])


def cutover(args):
    args.source_root = args.source_root.resolve(strict=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.source_root))
    from qwen_sft.checkpoint import load_completion

    run, resume, launch, script_text, fingerprints = approved(args)
    training = run / "training"
    telemetry = training / "telemetry/steps.jsonl"
    step = args.checkpoint_step
    if args.check:
        subprocess.run(["bash", "-n"], input=script_text, text=True, check=True)
        print(json.dumps({"run": str(run), "step": latest_iteration(telemetry),
                          "wait_for_checkpoint": step, "resume_config": str(resume)}))
        return

    control = run / f"checkpoint-cutover-{step:07d}"
    require(not control.is_symlink(), "unsafe cutover directory")
    control.mkdir(mode=0o700, exist_ok=True)
    with (control / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = control / "state.json"
        require(not path.exists(), "existing cutover state requires an operator review")
        state = {"checkpoint_step": step, "controller_pid": os.getpid(), "phase": "preflight"}
        state["original_fingerprints"] = fingerprints
        script = control / "start_node.sh"
        subprocess.run(["bash", "-n"], input=script_text, text=True, check=True)
        with script.open("x") as file:
            file.write(script_text)
        script.chmod(0o700)
        state["launcher_sha256"] = digest(script)
        nodes = launch["nodes"]
        original = [{**launch, "run": str(run), "rank": index, "nodes": len(nodes),
                     "init": launch.get("local_checkpoint_cache") or launch["init"]}
                    for index in range(len(nodes))]

        publish(path, state)
        try:
            remote(nodes[0], "port", {"port": args.port})
            initial = hosts_map(nodes, lambda index, host: remote(host, "probe", original[index]))
            state["phase"] = "waiting"
            state["verified_torchrun_pids"] = [entry["torchrun"]["pid"] for entry in initial]
            publish(path, state)
            marker = training / f"completed/iteration-{step:07d}.json"
            tracker = training / "checkpoints/latest_checkpointed_iteration.txt"

            def checkpoint_ready():
                latest = latest_iteration(telemetry)
                require(latest <= step, f"training already advanced to {latest} beyond the cutover checkpoint")
                require(not any(run.glob("node-*/exit")), "original launcher exited before the cutover")
                return marker.is_file() and tracker.is_file() and tracker.read_text().strip() == str(step)

            wait_until(args.wait_hours * 3600, checkpoint_ready, "checkpoint did not become durable in time")
            completion = load_completion(training, step, expected_dp_size=56)
            require(completion.model_directory == training / f"checkpoints/iter_{step:07d}",
                    "unexpected checkpoint destination")
            verify_native_train_state(completion)
            approved(args, fingerprints)
            require(digest(script) == state["launcher_sha256"], "the immutable resume launcher changed")
            if any((control / f"node-{index}").exists() for index in range(len(nodes))):
                raise RuntimeError("resume attempt already exists")
            verified = hosts_map(nodes, lambda index, host: remote(host, "probe", original[index]))
            require(verified == initial, "original process identity changed while waiting")
            require(latest_iteration(telemetry) == step, "latest logged step is not the approved cutover boundary")
            require(checkpoint_ready(), "checkpoint tracker changed during cutover preflight")
            state["phase"] = "stopping-original"
            publish(path, state)
            hosts_map(nodes, lambda index, host: remote(
                host, "term", {"verified": verified[index], "receipt": str(control / f"node-{index}.term")}
            ))

            def original_is_idle():
                return len(list(run.glob("node-*/exit"))) == len(nodes) and all(
                    sample["idle"] for sample in hosts_map(
                        nodes, lambda index, host: remote(host, "idle", verified[index])
                    )
                )

            wait_until(180, original_is_idle, "original job has not fully exited or a GPU is occupied")
            with (training / "run.lock").open("a") as training_lock:
                fcntl.flock(training_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                require(latest_iteration(telemetry) == step, "telemetry advanced past the approved checkpoint")
                require(load_completion(training, step, expected_dp_size=56) == completion,
                        "checkpoint changed after original shutdown")
                verify_native_train_state(completion)
                approved(args, fingerprints)
                require(digest(script) == state["launcher_sha256"], "the immutable resume launcher changed")
                remote(nodes[0], "port", {"port": args.port})
            state["phase"] = "launching-resume"
            publish(path, state)
            hosts_map(nodes, lambda index, host: detach(host, index, run=run, resume=resume,
                                                       launch=launch, args=args, control=control, script=script))
            state["phase"] = "resume-initializing"
            publish(path, state)

            def resume_progress():
                require(not any(control.glob("node-*/exit")), "a resumed launcher exited during initialization")
                return latest_iteration(telemetry) > step and (
                    training / f"run_config_resume_{step}.json"
                ).is_file() and (training / f"native_config_resume_{step}.json").is_file()

            wait_until(1800, resume_progress, "resumed job did not publish a new optimizer step")
            native = json.loads((training / f"native_config_resume_{step}.json").read_bytes())
            require(native["checkpoint"]["save_interval"] == 100, "resumed checkpoint interval is not 100")
            state["phase"] = "resumed"
            state["last_observed_step"] = latest_iteration(telemetry)
            publish(path, state)
        except BaseException as exc:
            state["failure_phase"] = state["phase"]
            state["phase"] = "blocked"
            state["error"] = str(exc)
            publish(path, state)
            raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path, help="Frozen src directory containing qwen_sft")
    parser.add_argument("--resume-config", required=True, type=Path)
    parser.add_argument("--old-code-sha", required=True)
    parser.add_argument("--new-code-sha", required=True)
    parser.add_argument("--resume-config-sha", required=True)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--wait-hours", type=float, default=24)
    parser.add_argument("--check", action="store_true", help="Validate inputs and shell syntax without writing or contacting nodes")
    args = parser.parse_args()
    if not all(HASH.fullmatch(value) for value in (
        args.old_code_sha, args.new_code_sha, args.resume_config_sha
    )):
        parser.error("approved digests must be lowercase SHA-256")
    if args.checkpoint_step < 1 or not math.isfinite(args.wait_hours) or args.wait_hours <= 0:
        parser.error("the checkpoint step and wait window must be positive")
    return args


if __name__ == "__main__":
    cutover(parse_args())
