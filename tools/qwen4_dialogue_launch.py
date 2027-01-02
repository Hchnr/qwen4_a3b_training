"""Prepare or explicitly submit a fresh 128-GPU Qwen4 dialogue run after the 27B run.

Default/--dry-run checks local files only. --check-nodes also checks the live
cluster without submitting. Only --execute can create a training attempt.
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

from . import qwen38_monitor_128 as monitor
from . import qwen38_resume_128 as controller


# Replay the reviewed production environment, not a resumed copy or arbitrary
# shell from an attempt. The two interfaces below are also used by the monitor.
TEMPLATE_SHA256 = "0c9e42fd52a1f35c9af4abfcf7a43a08526ff62d538d176c01d2f12f17defb8a"
PREVIOUS_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, SyntaxError, ImportError, subprocess.SubprocessError)
RELAY_FILES = ("start_128_online.py", "online_relay.py", "swanlab_telemetry_relay.py")


def node_script(previous_root):
    raw = (previous_root / "start_node.sh").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("Unrecognized 27B production node template")
    return (raw.decode()
            .replace('/tmp/qwen38-dialogue-', '/tmp/qwen4-a3b-')
            .replace('"${SWANLAB_NAME:-${run##*/}}"', '"qwen4-a3b-${run##*/}"')
            .replace('export QWEN_SFT_COMPILE_STATS=1',
                     'export NUMPY_MADVISE_HUGEPAGE=0\n'
                     'export MCORE_QSA_SPARSE_BACKEND=flex\nexport QWEN_SFT_COMPILE_STATS=1'))


def relay_settings(root):
    for name in RELAY_FILES:
        tree = ast.parse((root / name).read_text(), filename=name)
        if name == "online_relay.py":
            paths = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id in {"credential", "sdk_python"}}
    return {key: paths[key] for key in ("credential", "sdk_python")}


def active(root):
    attempt = Path((root / "prod-128-current").read_text().strip()).resolve(strict=True)
    if attempt.parent != root or not controller.ATTEMPT.fullmatch(attempt.name):
        raise ValueError("27B pointer is outside its attempt lineage")
    return attempt


def previous_run(root):
    attempt = active(root)
    launch = json.loads((attempt / "launch.json").read_text())
    nodes = launch["nodes"]
    if (len(nodes) != 16 or len(set(nodes)) != 16 or not all(controller.HOST.fullmatch(h) for h in nodes)
            or launch.get("save") is not True or not launch["python"] or not launch["pythonpath_prefix"]):
        raise ValueError("Expected 16 distinct 27B production hosts and the training runtime")
    training = Path(launch.get("training_root") or attempt / "training").resolve(strict=True)
    if (training.name != "training" or training.parent.parent != root
            or not controller.ATTEMPT.fullmatch(training.parent.name)):
        raise ValueError("27B checkpoint directory is outside its attempt lineage")
    snapshot = json.loads((training / "run_config.json").read_text())
    if snapshot["world_size"] != 128 or snapshot["settings"]["model"]["hf_revision"] != PREVIOUS_REVISION:
        raise ValueError("Expected the 128-GPU Qwen3.8-27B run")
    return attempt, launch, snapshot


def ensure_fresh(root):
    if os.path.lexists(root / "prod-128-current") or controller.attempt_dirs(root):
        raise ValueError("Qwen4 attempt already exists; inspect it with the monitor before any resume")


def init_inventory(init, cache=None):
    if (init.parent / "exit").read_text().strip() != "0":
        raise ValueError("The initialization export did not exit cleanly")
    if (init / "latest_checkpointed_iteration.txt").read_text().strip() != "0":
        raise ValueError("Expected fresh iteration-zero Bridge weights")
    directory = init / "iter_0000000"
    metadata = (directory / ".metadata").read_bytes()
    files = {p.name: p.stat().st_size for p in directory.glob("*.distcp") if p.is_file()}
    if not metadata or not files or not all(files.values()):
        raise ValueError("Incomplete iteration-zero DCP initialization")
    # The staging job checks every byte once. Avoid rereading the whole model
    # on 16 hosts immediately before submission.
    raw = (init.parent / "SHA256SUMS").read_bytes()
    version = hashlib.sha256(raw).hexdigest()
    if cache and Path(cache) != Path(f"/tmp/qwen4-a3b-init-0101-{version[:12]}/init"):
        raise ValueError("Node cache path is not pinned to the current initialization manifest")
    expected = {}
    for line in raw.decode().splitlines():
        entry = re.fullmatch(r"([0-9a-f]{64}) [ *](?:\./)?(.+)", line)
        if not entry or entry[2] in expected:
            raise ValueError("Invalid or duplicate SHA256SUMS record")
        expected[entry[2]] = entry[1]
    artifacts = {str(p.relative_to(init)): p for p in init.rglob("*") if p.is_file()}
    if set(artifacts) != set(expected) or any(path.is_symlink() for path in artifacts.values()):
        raise ValueError("Incomplete or unexpected Bridge initialization files")
    if json.loads((directory / "metadata.json").read_text()).get("sharded_backend") != "torch_dist":
        raise ValueError("Expected a torch_dist Bridge initialization")
    for name, path in artifacts.items():
        if not name.endswith(".distcp") and expected[name] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Initialization fingerprint mismatch: {path}")
    return dict(metadata=hashlib.sha256(metadata).hexdigest(), files=files,
                sizes={k: p.stat().st_size for k, p in artifacts.items()},
                cache_version=version if cache else None)


def verify_epoch_schedule(train, epochs):
    if len(epochs) != 3 or train.train_iters != sum(epochs):
        raise ValueError("Expected three complete Qwen4 dialogue epochs")
    if (train.lr_decay_iters or train.train_iters) != train.train_iters:
        raise ValueError("LR decay must end at the last update of the third epoch")


def verify_recipe(config, source, packages):
    # Imports must use the exact package passed to torchrun, even when the
    # controller is installed on a CPU-only machine with a different torch.
    sys.path.insert(0, str(source))
    try:
        if not (source / "qwen_sft/train.py").is_file():
            raise ValueError("The pinned source does not contain qwen_sft/train.py")
        from qwen_sft import assets
        from qwen_sft.config import load_run_settings
        from qwen_sft.data.bfd import read_bfd_plan_manifest
        from qwen_sft.data.dialogue_training import DialogueInputs, open_training_plan

        if Path(assets.__file__).resolve() != source / "qwen_sft/assets.py":
            raise ValueError("Controller imported a different training snapshot")
        settings = load_run_settings(config)
        data, train = settings.data.dialogue, settings.train
        if (not settings.model.is_qwen4 or not data or not data.plan or settings.ordinary_dp_size(128) != 128
                or settings.gradient_accumulation(128) != 7 or settings.sft.sequence_length not in (33792, 40000)
                or settings.sft.max_sequence_length != 32768
                or (train.save_interval, train.checkpoint_keep_last, train.checkpoint_keep_every) != (50, 3, 1000)):
            raise ValueError("Expected pinned Qwen4 dialogue, DP128/GA7, 33792 or 40000 packs and 50/3/1000 saving")
        if (train.lr_decay_style, train.lr, train.min_lr, train.vision_lr, train.warmup_iters) != (
            "cosine", 2e-5, 2e-7, 2e-6, 100
        ):
            raise ValueError("Unexpected dialogue learning-rate schedule")
        assets.verify_model_assets(settings.model.hf_path, settings.model.hf_revision)
        meta, digest = read_bfd_plan_manifest(data.plan, expected_sha256=data.plan_sha256)
        verify_epoch_schedule(train, meta["epochs"])
        versions = meta["identity"]["versions"]
        if any(versions[k] != packages[k] for k in versions.keys() & packages.keys()):
            raise ValueError("The plan package versions disagree with the production runtime")
        with closing(DialogueInputs(settings)) as inputs:
            if versions.keys() != inputs.identity["versions"].keys() or not all(versions.values()):
                raise ValueError("Incomplete dialogue encoder version pins")
            # Validate every other part of the identity on the controller.
            # The actual versions are independently checked on ALL 16 hosts.
            pinned = SimpleNamespace(catalogs=inputs.catalogs, identity={**inputs.identity, "versions": versions})
            plan = open_training_plan(settings, pinned, 128)
        return dict(versions=versions, paths=[data.plan, data.action_root, data.vqa_root, data.vqa_media_root,
                                            data.vqa_manifest, settings.model.hf_path],
                    train_iters=plan.updates, lr_decay_iters=train.lr_decay_iters or train.train_iters,
                    epochs=meta["epochs"], plan_sha256=digest,
                    config_sha256=settings.fingerprint)
    finally:
        sys.path.pop(0)


# No CUDA imports, cache generation, credential reads or writes on training nodes.
NODE_PROBE = r"""
from importlib import metadata
from pathlib import Path
import hashlib, json, os, socket, stat, subprocess, sys

spec = json.loads(sys.argv[1])
errors = []
def query(field):
    return subprocess.check_output(["nvidia-smi", "--query-" + field, "--format=csv,noheader,nounits"],
                                   text=True, timeout=8).strip().splitlines()

gpus = [[int(x) for x in row.split(",")] for row in query("gpu=memory.used,utilization.gpu")]
apps = query("compute-apps=pid")
if len(gpus) != 8:
    errors.append("expected eight visible GPUs")
for key, expected in spec["packages"].items():
    try:
        actual = metadata.version(key)
    except metadata.PackageNotFoundError:
        actual = None
    if actual != expected:
        errors.append(f"{key}: {actual} != {expected}")
for path in spec["paths"]:
    if not os.access(path, os.R_OK):
        errors.append("missing or unreadable " + path)
if spec.get("relay"):
    relay = spec["relay"]
    if not os.access(relay["sdk_python"], os.X_OK):
        errors.append("missing relay runtime")
    if not os.access(relay["credential"], os.R_OK):
        errors.append("missing relay credential")
    else:
        info = Path(relay["credential"]).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or not info.st_size:
            errors.append("invalid relay credential file permissions or type")
if spec.get("inventory"):
    init = Path(spec["init"])
    directory = init / "iter_0000000"
    try:
        expected = spec["inventory"]
        actual = {str(f.relative_to(init)): f.stat() for f in init.rglob("*") if f.is_file()}
        if ((init / "latest_checkpointed_iteration.txt").read_text().strip() != "0"
                or hashlib.sha256((directory / ".metadata").read_bytes()).hexdigest() != expected["metadata"]
                or {name: info.st_size for name, info in actual.items()} != expected["sizes"]):
            errors.append("initialization inventory mismatch")
        if expected["cache_version"]:
            proof = json.loads((init.parent / "verified.json").read_text())
            if (proof["version"] != expected["cache_version"] or proof["host"] != socket.gethostname()
                    or proof["cache"] != str(init)
                    or proof["verified_files"] != {k: [v.st_ino, v.st_mtime_ns] for k, v in actual.items()}):
                errors.append("the node-local initialization cache has changed since SHA-256 verification")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        errors.append(str(exc))
print(json.dumps(dict(errors=errors, address=socket.gethostbyname(socket.gethostname()),
                      idle=len(gpus) == 8 and not apps and not any(map(any, gpus)),
                      gpus=len(gpus), applications=len(apps), max_memory_mib=max((g[0] for g in gpus), default=None))))
"""


def check_cluster(attempt, old, launch, spec, relay):
    def probe(host):
        try:
            options = {**spec, "relay": relay if host == launch["nodes"][0] else None}
            command = ["env", "PYTHONDONTWRITEBYTECODE=1", "CUDA_VISIBLE_DEVICES=",
                       "PYTHONPATH=" + spec["pythonpath"], launch["python"], "-", json.dumps(options)]
            result = json.loads(controller.ssh(host, command, script=NODE_PROBE))
            return dict(result, host=host)
        except ERRORS as exc:
            return dict(host=host, idle=False, errors=[str(exc)])

    with ThreadPoolExecutor(max_workers=16) as pool:
        nodes = list(pool.map(probe, launch["nodes"]))
    print("nodes=" + json.dumps(nodes))
    status, report = monitor.inspect_attempt(attempt)
    print(f"previous_status={monitor.STATUSES[status]} reasons={report['reasons']}")
    if (report["launch"] != old or status in (10, 30) or any(node["errors"] for node in nodes)
            or len(report["states"]) != 16
            or len({node.get("address") for node in nodes}) != 16):
        raise ValueError("Previous attempt, node identities or production runtime could not be verified")
    if status != 20 or any(not node["idle"] for node in nodes):
        return False
    if any(s["supervisor"] or s["torchrun"] or s["workers"] or s["exit"] != "0" for s in report["states"]):
        return False
    from qwen_sft.checkpoint import load_completion

    completion = load_completion(report["training"], iteration=report["horizon"], expected_dp_size=128)
    if not all((completion.model_directory / name).is_file() for name in (".metadata", "train_state.pt")):
        raise ValueError("27B final checkpoint lacks model or training state")
    launch["address"] = nodes[0]["address"]
    launch["port"] = controller.choose_port(launch)
    return True


def submit(root, previous, launch, script):
    attempt = root / "prod-128-a01"
    with ((root / "prod-128-restart.lock").open("a") as lock,
          (previous.parent / "prod-128-restart.lock").open("r") as old_lock):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(old_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        ensure_fresh(root)
        # Verifying the preceding run's final 128-rank checkpoint can take a
        # while. Sample GPU memory, utilization and processes again at cutover.
        def idle(host):
            return controller.ssh(host, ["/usr/bin/python3", "-"], script=controller.GPU_SCRIPT) == "1"

        with ThreadPoolExecutor(max_workers=16) as pool:
            if not all(pool.map(idle, launch["nodes"])):
                raise ValueError("GPU occupancy changed during preflight")
        if active(previous.parent) != previous:
            raise ValueError("The 27B attempt changed during preflight")
        attempt.mkdir()
        controller.atomic_text(attempt / "start_node.sh", script)
        (attempt / "start_node.sh").chmod(0o700)
        launch.update(started_at=time.time(), predecessor=str(previous))
        controller.atomic_text(attempt / "launch.json", json.dumps(launch, indent=2) + "\n")
        controller.atomic_text(root / "prod-128-current", str(attempt) + "\n")
        try:
            # The shared dispatcher passes training_root as the third positional
            # node argument. A fresh invocation takes --init there, never --resume.
            initial = launch["local_checkpoint_cache"] or launch["init"]
            controller.dispatch(attempt, {**launch, "training_root": initial})
        except Exception as exc:
            controller.atomic_text(attempt / "submission-error", str(exc) + "\n")
            raise
        print(f"STATUS=SUBMITTED attempt={attempt}", flush=True)
        try:
            subprocess.run([sys.executable, str(root / "start_128_online.py"), str(attempt)], check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Training submitted; check the SwanLab relay separately: {exc}", file=sys.stderr)
    return 0


def run(args):
    root, previous = args.root.resolve(strict=True), args.previous_root.resolve(strict=True)
    if root.is_relative_to(previous) or previous.is_relative_to(root):
        raise ValueError("Qwen4 and 27B need independent roots")
    ensure_fresh(root)
    attempt, old, snapshot = previous_run(previous)
    row, _ = monitor.latest_step(attempt / "training/telemetry/steps.jsonl")
    horizon = snapshot["settings"]["train"]["train_iters"]
    print(f"previous={attempt} progress={(row or {}).get('iteration', 'NA')}/{horizon}")
    script = node_script(previous)
    env = dict(line.strip().split("=", 1) for line in script.splitlines()
               if line.strip().startswith(("repo=", "megatron=", "swanlab_site=")))
    megatron = env["megatron"].strip('"').replace("$repo", env["repo"])
    config, source, init = (path.resolve() for path in (args.config, args.source_root, args.init))
    if (init == Path(old["init"]).resolve()
            or (args.checkpoint_cache and args.checkpoint_cache == old.get("local_checkpoint_cache"))):
        raise ValueError("Cannot initialize Qwen4 from the 27B weights")
    if args.checkpoint_cache and not Path(args.checkpoint_cache).is_absolute():
        raise ValueError("A pre-staged checkpoint cache needs an absolute node-local path")
    if not 1024 <= args.port <= 65535:
        raise ValueError("Invalid rendezvous port")
    launch = {k: old[k] for k in ("nodes", "python", "pythonpath_prefix", "save")}
    launch.update(source_root=str(source), init=str(init), config=str(config), local_checkpoint_cache=args.checkpoint_cache,
                  port=args.port, address=old["address"])
    pythonpath = ":".join((launch["pythonpath_prefix"], str(source), megatron, env["swanlab_site"]))
    spec = dict(pythonpath=pythonpath, packages=snapshot["packages"].copy(), init=args.checkpoint_cache or str(init),
                paths=[*pythonpath.split(":"), str(source / "qwen_sft/train.py"), str(config), str(init)])
    issues, relay = [], None
    try:
        relay = relay_settings(root)
    except ERRORS as exc:
        issues.append(f"relay: {exc}")
    try:
        spec["inventory"] = init_inventory(init, args.checkpoint_cache)
        print(f"init={init} dcp_files={len(spec['inventory']['files'])}")
    except ERRORS as exc:
        issues.append(f"weights: {exc}")
    try:
        recipe = verify_recipe(config, source, spec["packages"])
        spec["packages"].update(recipe.pop("versions"))
        spec["paths"].extend(recipe.pop("paths"))
        print("recipe=" + json.dumps(recipe))
    except ERRORS as exc:
        issues.append(f"recipe: {exc}")
    for issue in issues:
        print(f"problem={issue}")
    if args.execute or args.check_nodes:
        ready = check_cluster(attempt, old, launch, spec, relay)
        if active(previous) != attempt:
            raise ValueError("27B attempt changed during preflight")
        if not issues and not ready:
            print("STATUS=WAITING")
            return 2
    if issues:
        print("STATUS=BLOCKED")
        return 3
    if args.execute:
        return submit(root, attempt, launch, script)
    print("STATUS=READY" if args.check_nodes else "STATUS=LOCAL_READY")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for option in ("root", "previous-root", "source-root", "config", "init"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--checkpoint-cache", help="Pre-staged, verified node-local init directory on every host")
    parser.add_argument("--port", type=int, default=29567)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Only check local artifacts (default)")
    mode.add_argument("--check-nodes", action="store_true", help="Include read-only SSH preflight")
    mode.add_argument("--execute", action="store_true", help="Run preflight and submit once if all gates pass")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except ERRORS as exc:
        print(f"STATUS=BLOCKED reason={exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
