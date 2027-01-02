import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import qwen4_dialogue_launch as launch


def test_production_decay_tracks_all_three_packed_epochs():
    train = SimpleNamespace(train_iters=3211, lr_decay_iters=3211)
    epochs = [1070, 1071, 1070]
    launch.verify_epoch_schedule(train, epochs)
    train.lr_decay_iters = None
    launch.verify_epoch_schedule(train, epochs)
    with pytest.raises(ValueError, match="three complete"):
        launch.verify_epoch_schedule(train, [3211])
    with pytest.raises(ValueError, match="three complete"):
        launch.verify_epoch_schedule(train, [1070] * 3)
    train.lr_decay_iters = 1070
    with pytest.raises(ValueError, match="last update"):
        launch.verify_epoch_schedule(train, epochs)


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    previous, root = tmp_path / "27b", tmp_path / "a3b"
    old = previous / "prod-128-a02"
    training = old / "training"
    (training / "telemetry").mkdir(parents=True)
    (training / "telemetry/steps.jsonl").write_text('{"iteration": 1070}\n')
    (previous / "prod-128-current").write_text(str(old))
    (previous / "prod-128-restart.lock").touch()
    nodes = [f"worker-{i}" for i in range(16)]
    runtime = dict(nodes=nodes, python="/usr/bin/python", pythonpath_prefix="/deps", save=True,
                   init="/init-27b", local_checkpoint_cache="/tmp/27b", address="10.0.1.2", port=29557)
    (old / "launch.json").write_text(json.dumps(runtime))
    settings = dict(train=dict(train_iters=1070), model=dict(hf_revision=launch.PREVIOUS_REVISION))
    (training / "run_config.json").write_text(json.dumps(dict(world_size=128, settings=settings, packages={})))
    script = previous / "start_node.sh"
    script.write_text('repo=/repo\nmegatron="$repo/mlm"\nswanlab_site=/site\n'
                      'local_cache="/tmp/qwen38-dialogue-${run##*/}"\n'
                      'export SWANLAB_NAME="${SWANLAB_NAME:-${run##*/}}"\n'
                      'export QWEN_SFT_COMPILE_STATS=1\n'
                      'python -m qwen_sft.train --init "$init" --out "$run/training"\n')
    monkeypatch.setattr(launch, "TEMPLATE_SHA256", hashlib.sha256(script.read_bytes()).hexdigest())
    init = root / "weights/init"
    directory = init / "iter_0000000"
    directory.mkdir(parents=True)
    (init.parent / "exit").write_text("0")
    (init / "latest_checkpointed_iteration.txt").write_text("0")
    (directory / ".metadata").write_bytes(b"metadata")
    (directory / "metadata.json").write_text('{"sharded_backend":"torch_dist"}')
    (directory / "__0_0.distcp").write_bytes(b"weights")
    sums = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{path.relative_to(init)}\n"
                   for path in sorted(init.rglob("*")) if path.is_file())
    (init.parent / "SHA256SUMS").write_text(sums)
    cache = f"/tmp/qwen4-a3b-init-0101-{hashlib.sha256(sums.encode()).hexdigest()[:12]}/init"
    for name in launch.RELAY_FILES:
        (root / name).write_text("credential = '/mock'\nsdk_python = '/python'\n")
    args = ["--previous-root", str(previous), "--root", str(root), "--source-root", str(root / "source"),
            "--config", str(root / "train.toml"), "--init", str(init), "--checkpoint-cache", cache]
    monkeypatch.setattr(launch, "verify_recipe", lambda *_: dict(versions={}, paths=[]))
    calls = []
    state = SimpleNamespace(status=20, busy=False, error=False, supervisor=None, exit="0")

    def ssh(host, arguments, *, script):
        if script == launch.controller.GPU_SCRIPT:
            return "0" if getattr(state, "became_busy", False) and host == nodes[4] else "1"
        assert script == launch.NODE_PROBE
        calls.append(host)
        assert "CUDA_VISIBLE_DEVICES=" in arguments
        options = json.loads(arguments[-1])
        assert options["init"] == cache
        assert bool(options["relay"]) == (host == nodes[0])
        return json.dumps(dict(idle=not (state.busy and host == nodes[3]), address=f"10.0.0.{nodes.index(host)+1}",
                               errors=["missing pin"] if state.error and host == nodes[2] else []))

    def inspect(attempt):
        assert attempt == old
        states = [dict(supervisor=state.supervisor, torchrun=None, workers=[], exit=state.exit) for _ in nodes]
        return state.status, dict(launch=runtime, reasons=[], training=training, horizon=1070, states=states)

    monkeypatch.setattr(launch.controller, "ssh", ssh)
    monkeypatch.setattr(launch.monitor, "inspect_attempt", inspect)
    monkeypatch.setattr(launch.controller, "choose_port", lambda _: 29568)
    monkeypatch.setattr(launch.controller, "stop_attempt", lambda *_: pytest.fail("must never stop a process"))
    monkeypatch.setattr(launch.controller, "dispatch", lambda *_: pytest.fail("unexpected dispatch"))
    monkeypatch.setattr(launch.subprocess, "run", lambda *_a, **_kw: pytest.fail("unexpected command"))
    return SimpleNamespace(root=root, old=old, state=state, calls=calls, args=args, init=init, cache=cache)


def completed(deployment, monkeypatch):
    from qwen_sft import checkpoint

    directory = deployment.old / "training/checkpoints/iter_0001070"
    directory.mkdir(parents=True)
    for name in (".metadata", "train_state.pt"):
        (directory / name).write_text("data")

    def load(run, *, iteration, expected_dp_size):
        assert run == deployment.old / "training" and iteration == 1070 and expected_dp_size == 128
        return SimpleNamespace(model_directory=directory)

    monkeypatch.setattr(checkpoint, "load_completion", load)
    return directory


def test_default_never_contacts_nodes_or_writes_state(deployment, capsys):
    before = set(deployment.root.rglob("*"))
    assert launch.main(deployment.args) == 0
    assert "STATUS=LOCAL_READY" in capsys.readouterr().out
    assert not deployment.calls and set(deployment.root.rglob("*")) == before


@pytest.mark.parametrize("state, expected", [
    ({"status": 0, "busy": True}, 2), ({"status": 10}, 3), ({"status": 30}, 3),
    ({"busy": True}, 2), ({"error": True}, 3), ({"supervisor": {"pid": 1}}, 2), ({"exit": "1"}, 2),
])
def test_no_submission_if_predecessor_or_one_gpu_not_ready(deployment, state, expected):
    vars(deployment.state).update(state)
    assert launch.main([*deployment.args, "--execute"]) == expected
    assert len(set(deployment.calls)) == 16
    assert not (deployment.root / "prod-128-current").exists()
    assert not launch.controller.attempt_dirs(deployment.root)


def test_check_nodes_even_when_weights_pending_or_invalid(deployment):
    deployment.state.status = 0
    (deployment.init.parent / "exit").unlink()
    assert launch.main([*deployment.args, "--check-nodes"]) == 3
    assert len(set(deployment.calls)) == 16
    assert not (deployment.root / "prod-128-restart.lock").exists()


def test_refuse_mismatched_initialization_manifest_or_cache(deployment):
    with pytest.raises(ValueError, match="cache"):
        launch.init_inventory(deployment.init, "/tmp/other/init")
    (deployment.init / "iter_0000000/.metadata").write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        launch.init_inventory(deployment.init, deployment.cache)


def test_do_not_trust_exit_zero_without_full_completion(deployment, monkeypatch):
    model = completed(deployment, monkeypatch)
    (model / "train_state.pt").unlink()
    assert launch.main([*deployment.args, "--execute"]) == 3
    assert not launch.controller.attempt_dirs(deployment.root)


def test_read_only_preflight_does_not_submit_or_reserve(deployment, monkeypatch, capsys):
    completed(deployment, monkeypatch)
    before = set(deployment.root.rglob("*"))
    assert launch.main([*deployment.args, "--check-nodes"]) == 0
    assert "STATUS=READY" in capsys.readouterr().out
    assert set(deployment.root.rglob("*")) == before


def test_submit_preserves_monitor_and_resume_interfaces_and_rejects_duplicates(deployment, monkeypatch):
    completed(deployment, monkeypatch)
    root, d = deployment.root, deployment
    sent, relays = [], []
    monkeypatch.setattr(launch.controller, "dispatch", lambda attempt, payload: sent.append((attempt, payload)))
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **_: relays.append(argv))
    assert launch.main([*d.args, "--execute"]) == 0
    attempt = root / "prod-128-a01"
    assert (root / "prod-128-current").read_text().strip() == str(attempt)
    assert not (attempt / "training").exists()
    payload = json.loads((attempt / "launch.json").read_text())
    assert "training_root" not in payload and "resume_from_step" not in payload
    assert payload["address"] == "10.0.0.1" and payload["port"] == 29568
    assert payload["init"] == str(d.init) and payload["local_checkpoint_cache"] == d.cache
    assert sent == [(attempt, {**payload, "training_root": d.cache})]
    assert relays[0][1:] == [str(root / "start_128_online.py"), str(attempt)]
    script = (attempt / "start_node.sh").read_text()
    assert "MCORE_QSA_SPARSE_BACKEND=flex" in script and "/tmp/qwen4-a3b-" in script
    assert script.index("export NUMPY_MADVISE_HUGEPAGE=0") < script.index("-m qwen_sft.train")
    assert "export NUMPY_MADVISE_HUGEPAGE=0" in launch.controller.node_script(attempt / "training")
    assert 'SWANLAB_NAME="qwen4-a3b-${run##*/}"' in script
    assert '--resume "$init" --out "$init"' in launch.controller.node_script(attempt / "training")
    assert launch.main([*d.args, "--execute"]) == 3
    assert len(sent) == 1


def test_partial_dispatch_is_retained_and_never_implicitly_retried(deployment, monkeypatch):
    completed(deployment, monkeypatch)

    def fail(*_):
        raise RuntimeError("partial submission")

    monkeypatch.setattr(launch.controller, "dispatch", fail)
    assert launch.main([*deployment.args, "--execute"]) == 3
    attempt = deployment.root / "prod-128-a01"
    assert (attempt / "submission-error").is_file()
    assert launch.main([*deployment.args, "--execute"]) == 3
    assert len(deployment.calls) == 16


def test_recheck_occupancy_after_final_checkpoint_validation(deployment, monkeypatch):
    completed(deployment, monkeypatch)
    deployment.state.became_busy = True
    assert launch.main([*deployment.args, "--execute"]) == 3
    assert not launch.controller.attempt_dirs(deployment.root)


@pytest.mark.parametrize("budget", [33792, 40000])
def test_recipe_checks_cpu_identity_but_uses_training_host_versions(tmp_path, monkeypatch, budget):
    from qwen_sft import assets, config
    from qwen_sft.data import bfd, dialogue_training
    from dataclasses import replace

    run = Path(__file__).resolve().parents[2] / "configs/run/qwen4_128gpu_dialogue_v121.toml"
    settings = config.load_run_settings(run)
    dialogue = replace(settings.data.dialogue, plan=str(tmp_path), plan_sha256="f" * 64)
    settings = replace(settings, data=replace(settings.data, dialogue=dialogue),
                       sft=replace(settings.sft, pack_token_budget=budget),
                       train=replace(settings.train, train_iters=3210, lr_decay_iters=3210))
    monkeypatch.setattr(config, "load_run_settings", lambda _: settings)
    monkeypatch.setattr(assets, "verify_model_assets", lambda *_: None)
    meta = dict(identity={"versions": {"torch": "2.13"}}, epochs=[1070] * 3)
    monkeypatch.setattr(bfd, "read_bfd_plan_manifest", lambda *_a, **_kw: (meta, dialogue.plan_sha256))
    local = SimpleNamespace(identity={"versions": {"torch": "2.12"}, "encoder_sha256": "observed"},
                            catalogs=(), close=lambda: None)
    monkeypatch.setattr(dialogue_training, "DialogueInputs", lambda _: local)

    def verify(_settings, pinned, size):
        assert pinned.identity == {"versions": {"torch": "2.13"}, "encoder_sha256": "observed"}
        assert local.identity["versions"]["torch"] == "2.12" and size == 128
        return SimpleNamespace(updates=sum(meta["epochs"]))

    monkeypatch.setattr(dialogue_training, "open_training_plan", verify)
    source = Path(assets.__file__).resolve().parents[1]
    recipe = launch.verify_recipe(run, source, {"torch": "2.13"})
    assert recipe["versions"] == {"torch": "2.13"}
    assert recipe["lr_decay_iters"] == recipe["train_iters"] == 3210
    with pytest.raises(ValueError, match="production runtime"):
        launch.verify_recipe(run, source, {"torch": "2.11"})


@pytest.mark.parametrize("busy,apps,expected", [(False, "", True), (False, "129", False), (True, "", False)])
def test_remote_probe_without_real_gpu_or_network(deployment, monkeypatch, capsys, busy, apps, expected):
    import socket

    spec = dict(paths=[], packages={}, init=str(deployment.init), inventory=launch.init_inventory(deployment.init))
    monkeypatch.setattr(launch.sys, "argv", ["-", json.dumps(spec)])
    monkeypatch.setattr(socket, "gethostbyname", lambda _: "10.0.0.1")

    def fake_smi(argv, **kwargs):
        assert argv[0] == "nvidia-smi"
        if argv[1] == "--query-compute-apps=pid":
            return apps
        assert argv[1] == "--query-gpu=memory.used,utilization.gpu"
        return "0, 0\n" * 7 + ("1, 0\n" if busy else "0, 0\n")

    monkeypatch.setattr(launch.subprocess, "check_output", fake_smi)
    exec(launch.NODE_PROBE, {})
    result = json.loads(capsys.readouterr().out)
    assert result["idle"] == expected and not result["errors"]


def test_remote_probe_rejects_cache_mutation_even_when_size_is_unchanged(deployment, monkeypatch, capsys):
    import socket

    root = deployment.init
    inv = launch.init_inventory(root, deployment.cache)
    spec = dict(paths=[], packages={}, init=str(root), inventory=inv)
    monkeypatch.setattr(launch.sys, "argv", ["-", json.dumps(spec)])
    monkeypatch.setattr(socket, "gethostbyname", lambda _: "10.0.0.1")
    monkeypatch.setattr(launch.subprocess, "check_output",
                        lambda args, **kw: "" if "apps" in args[1] else "0, 0\n" * 8)
    proof = dict(version=inv["cache_version"], host=socket.gethostname(), cache=str(root),
                 verified_files={name: [entry.st_ino, entry.st_mtime_ns]
                                 for name in inv["sizes"] for entry in [(root / name).stat()]})
    (root.parent / "verified.json").write_text(json.dumps(proof))
    exec(launch.NODE_PROBE, {})
    assert not json.loads(capsys.readouterr().out)["errors"]
    weights = root / "iter_0000000/__0_0.distcp"
    other = weights.with_suffix(".new")
    other.write_bytes(b"changed")
    other.replace(weights)
    exec(launch.NODE_PROBE, {})
    assert "changed since SHA-256" in json.loads(capsys.readouterr().out)["errors"][0]
