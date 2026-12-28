"""CPU contract for the opt-in TE training provenance and numeric audit."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/te_opaque_probe"))
from check_training import check
from certify import check_gdn_log


@pytest.fixture
def example(tmp_path):
    reference, candidate = tmp_path / "ref", tmp_path / "candidate"
    overlay, capture = tmp_path / "overlay", tmp_path / "capture"
    (overlay / "transformer_engine").mkdir(parents=True)
    (overlay / "transformer_engine/__init__.py").touch()
    capture.mkdir()
    reference.mkdir()
    (reference / "trace").mkdir()
    (reference / "supervisor.exit").write_text("0\n")
    (reference / "integrity.json").write_text(json.dumps({"status": "PASS"}))
    settings = {"train": {"precision": "bf16", "fp8": None, "optimizer_cpu_offload": False,
                          "compile": True, "compile_static": True}}
    (reference / "run_config.json").write_text(json.dumps({"settings": settings, "gradient_accumulation": 4,
                                                            "packages": {"torch": "pinned", "transformer-engine": "2.22"}}))
    audit = {"code": "abc", "trace_sha256": "same", "slots": 768, "flops_tf": 100.0,
             "loss": [1.0] * 24, "grad": [2.0] * 24, "mfu": 40.0, "seconds": 7.0, "nonpad_s": 100.0}
    (reference / "audit.json").write_text(json.dumps(audit))
    (reference / "train.log").write_text("number of skipped iterations: 0 | number of nan iterations: 0\n" * 24)
    for rank in range(8):
        rows = [{"iteration": 1 + i // 4, "dynamo_counters": {"unique_graphs": 3},
                 "cuda_alloc_retries": 0, "cuda_ooms": 0} for i in range(96)]
        (reference / "trace" / f"dp_rank_{rank:05d}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        record = {"rank": rank, "te_file": str(overlay / "transformer_engine/__init__.py"),
                  "custom_op_sha256": "ecc500b0a873ac654a2834fb110fd2260b96db998f7965f395bd30c2cc9cd5b3",
                  "torch_distribution": "pinned", "te_distribution": "2.22", "linear_registered": True,
                  "capture": {"te_linear_nodes": 1, "compile_fx_calls": 1},
                  "graph_breaks": 0}
        (capture / f"rank{rank:02d}.json").write_text(json.dumps(record))
    shutil.copytree(reference, candidate)
    return reference, candidate, capture, overlay


def test_identical_trajectory_passes_preliminary_audit(example):
    result = check(*example)
    assert result["status"] == "PRELIMINARY_PASS"
    assert len(result["ranks"]) == 8
    assert "not full-model" in result["limitations"]


@pytest.mark.parametrize("field,value", [("te_linear_nodes", 0), ("compile_fx_calls", 0)])
def test_missing_capture_is_rejected(example, field, value):
    reference, candidate, capture, overlay = example
    path = capture / "rank03.json"
    record = json.loads(path.read_text())
    record["capture"][field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="captured no|compile"):
        check(reference, candidate, capture, overlay)


def test_first_step_divergence_rejected(example):
    reference, candidate, capture, overlay = example
    path = candidate / "audit.json"
    audit = json.loads(path.read_text())
    audit["loss"][0] = 1.1
    path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="first-step loss"):
        check(reference, candidate, capture, overlay)


def test_changed_pack_and_skipped_step_rejected(example):
    reference, candidate, capture, overlay = example
    path = candidate / "audit.json"
    audit = json.loads(path.read_text())
    audit["trace_sha256"] = "different"
    path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="fixed-pack"):
        check(reference, candidate, capture, overlay)
    audit["trace_sha256"] = "same"
    path.write_text(json.dumps(audit))
    (candidate / "train.log").write_text("number of skipped iterations: 1 | number of nan iterations: 0\n" * 24)
    with pytest.raises(ValueError, match="skipped"):
        check(reference, candidate, capture, overlay)


def test_two_rank_summaries_can_share_one_log_line():
    log = "GDN compiled TE custom-op nodes: []\n" * 2
    log += "1 passed, 2 warnings1 passed, 2 warnings\n"
    log += "GDN compiled TE custom-op nodes: ['transformer_engine_compile.linear']\n" * 2
    log += "1 passed, 2 warnings\n" * 2
    check_gdn_log(log)
    with pytest.raises(ValueError):
        check_gdn_log(log.replace("transformer_engine_compile.linear", "other"))


def test_non_executable_recovery_runner_runs_via_bash_and_clears_rank_env(tmp_path):
    runner = tmp_path / "not-executable.sh"
    runner.write_text('printf "%s\\n" "$@"; printf "rank=%s pet=%s\\n" "${RANK-unset}" "${PET_NNODES-unset}"\n')
    runner.chmod(0o644)
    helper = Path(__file__).resolve().parents[2] / "tools/te_opaque_probe/invoke_recovery_runner.sh"
    env = dict(os.environ, RANK="7", PET_NNODES="2")
    with pytest.raises(PermissionError):
        subprocess.run([str(runner)], env=env, text=True, capture_output=True, check=True)
    result = subprocess.run(["bash", str(helper), str(runner), "literal argument", "second"],
                            env=env, text=True, capture_output=True, check=True)
    assert result.stdout.splitlines() == ["literal argument", "second", "rank=unset pet=unset"]
    assert runner.stat().st_mode & 0o777 == 0o644
    runner.write_text("exit 42\n")
    failed = subprocess.run(["bash", str(helper), str(runner)], env=env, text=True, capture_output=True)
    assert failed.returncode == 42
