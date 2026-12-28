#!/usr/bin/env bash
# Opt-in single-node eight-GPU BF16 training screen. This does not certify
# whole-model per-parameter gradient equivalence or convergence.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

probe_repo=$(cd "$(dirname "$0")/../.." && pwd -P)
base=${QWEN35_BENCH_BASE:-/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe}
python=${BF16_PY:?Set BF16_PY to the pinned shared CUDA runtime venv}
gate=${1:?Pass the completed signed-zero-safe two-rank GPU gate directory}
label=${2:?Pass a unique experiment label}
revision=${3:?Pass the pinned training source snapshot revision}
config=${4:?Pass the matching config name without .toml}
reference=${5:?Pass a successful same-node 24-step reference label}
[[ "$label" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && "$reference" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]
[[ "$revision" =~ ^[a-f0-9]{7,40}$ && "$config" =~ ^[A-Za-z0-9_]+$ ]]

archive="$base/src-$revision"
baseline="$base/results/$reference"
local_run="/tmp/qwen35-bf16-PXjBhe/$label"
results="$base/results/$label"
out="$base/runtime-recovery-1741/te-training-probe-$label"
capture="/tmp/qwen35-bf16-PXjBhe/$label-te-capture"
site="$base/runtime-recovery-1741/venv/lib/python3.12/site-packages"
flash="$base/flashqla-source"
test -s "$archive/configs/run/$config.toml"
test -s "$baseline/audit.json"
test ! -e "$local_run" && test ! -e "$results" && test ! -e "$base/$label.driver"
test ! -e "$out" && test ! -e "$capture"
mkdir "$out"
exec >"$out/runner.log" 2>&1
finish() { rc=$?; printf '%s\n' "$rc" >"$out/exit"; }
trap finish EXIT

# Guard the unchanged externally stored runner and audit scripts. They acquire
# the existing node lock themselves and refuse active GPU compute processes.
verify_scripts() {
  "$python" - "$base" <<'PY'
import hashlib, sys
from pathlib import Path
base=Path(sys.argv[1])
expected={
    "recovered-run24-gdn-cuda-conv-v1.sh": "4b00624803b588d3e30db5175c3381cbf07b69d2040fe572b1e9ab569bd48548",
    "run-after-node-recovery-v1.sh": "2c60e00b0c5b0fd55369b06699547387479c15248dc80c39500b0c9a9abcb23c",
    "audit.py": "f9f1f945914ee141c3de7399088ec4fc886fc1c1de6a152cd04502d3d3e2ef8d",
    "audit_fixed.py": "6a0f61dd8f30b1b273dd7cfe98b3f56a1e51d1694b600144a0823bfe45206a74",
}
for name, digest in expected.items():
    assert hashlib.sha256((base/name).read_bytes()).hexdigest()==digest, name
PY
}
verify_scripts
test "$(git -C "$flash" rev-parse HEAD)" = 096bcfc8606d107c88e8b8993a26e199622a32d9

# Require the exact same resolved configuration/source and physical node as
# the reference, so an A/B speedup is not inferred from cross-node variation.
env CUDA_VISIBLE_DEVICES='' PYTHONPATH="$archive/src:/tmp/qwen4-kickoff-megatron" "$python" - \
  "$archive" "$config" "$baseline" "$base/$reference.driver" <<'PY'
import hashlib, json, re, socket, sys
from pathlib import Path
from qwen_sft.config import load_run_settings
archive, config, baseline, driver=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4])
snapshot=json.loads((baseline/"run_config.json").read_text())
ref=json.loads((baseline/"audit.json").read_text())
assert (baseline/"supervisor.exit").read_text().strip()=="0"
assert json.loads((baseline/"integrity.json").read_text())["status"]=="PASS"
match=re.search(r"^host: ([^;]+);", driver.read_text())
assert match and socket.gethostname()==match.group(1), "reference belongs to another node"
settings=load_run_settings(archive/"configs/run"/(config+".toml"))
resolved=json.loads(json.dumps(settings.snapshot_dict()))
assert resolved==snapshot["settings"], "resolved config differs from reference"
assert settings.train.precision=="bf16" and settings.train.fp8 is None and not settings.train.optimizer_cpu_offload
assert settings.train.compile and settings.train.compile_static and settings.train.train_iters==24
assert settings.gradient_accumulation(settings.ordinary_dp_size(8))==4
package=archive/"src/qwen_sft"
sources=[(str(p.relative_to(package)),hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(package.rglob("*.py"))]
assert hashlib.sha256(json.dumps(sources).encode()).hexdigest()==ref["code"], "source differs from reference"
print("PASS: same node, exact source and resolved 24-step BF16 config",flush=True)
PY

# Re-run the saved dual-rank comparison, require the exact final GPU-gated
# overlay hash, check every TE package file against the pinned source, and
# copy it to this experiment's private directory. No shared venv is modified.
env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' "$python" \
  "$probe_repo/tools/te_opaque_probe/certify.py" --gate "$gate" --site "$site" \
  --destination "$out/overlay" >"$out/certificate.log"
mkdir "$capture"
export QWEN_TE_PROBE_CAPTURE=1 QWEN_TE_PROBE_OVERLAY="$out/overlay" QWEN_TE_PROBE_CAPTURE_DIR="$capture"
export QWEN_BF16_GDN_BACKEND_PATH="$probe_repo/tools/te_opaque_probe/prelude:$out/overlay:$flash"

env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    -u PET_NNODES -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
    "$base/run-after-node-recovery-v1.sh" recovered-run24-gdn-cuda-conv-v1.sh \
    "$label" "$revision" "$config"
verify_scripts

# Check that the certified private tree remained unchanged over training.
PYTHONPATH="$probe_repo/tools/te_opaque_probe" "$python" - "$out/certificate.log" "$out/overlay" <<'PY'
import json,sys
from pathlib import Path
from certify import tree_hash
cert=json.loads(Path(sys.argv[1]).read_text().splitlines()[-1])
assert cert["status"]=="PASS" and tree_hash(Path(sys.argv[2]))==cert["overlay_tree_sha256"]
PY

"$python" "$probe_repo/tools/te_opaque_probe/check_training.py" --reference "$baseline" \
  --candidate "$results" --capture-dir "$capture" --overlay "$out/overlay" --out "$out/training-audit.json"
cp -a "$capture" "$out/capture"
echo 'PASS: preliminary TE-overlay training audit; full-model gradient parity remains unverified'
