#!/usr/bin/env bash
# Entire node must be idle; no performance conclusions from this diagnostic.
set -euo pipefail
rev=${1:?committed revision prefix required}
label=${2:?new node-local attempt label required}
attempt=${3:?completed original baseline attempt directory required}
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$b/src-$rev"
: "${BF16_PY:?pinned worker venv python required}"
: "${QWEN35_GATE_GIT_REPO:?isolated git repository required}"
[[ "$label" =~ ^[[:alnum:]][[:alnum:]._-]*$ && "$attempt" == /tmp/qwen35-bf16-PXjBhe/* ]] || exit 2
root="/tmp/qwen35-bf16-PXjBhe/$label"
[[ ! -e "$root" && ! -L "$root" && -d "$repo" && -x "$BF16_PY" ]] || exit 2
mkdir -p /tmp/qwen35-bf16-PXjBhe
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9 || { echo 'benchmark lock held' >&2; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
    echo 'GPU compute process found; refusing diagnostic' >&2; exit 75
fi
mkdir "$root"
finish(){ rc=$?; trap - EXIT; printf '%s\n' "$rc" >"$root/exit"; exit "$rc"; }
trap finish EXIT
exec >"$root/driver.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$b/causalconv-v170-torch212-sm90/site:$b/flashqla-source:/tmp/qwen4-kickoff-tilelang.RXWLxo:/tmp/qwen4-kickoff-megatron:$repo:$repo/src"
while IFS= read -r name; do case "$name" in PET_*|TORCHELASTIC_*) unset "$name";; esac; done < <(compgen -e)
env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    "$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$rev"
printf 'host=%s pid=%s revision=%s attempt=%s utc=%s\n' "$(hostname)" "$$" "$rev" "$attempt" "$(date -uIs)"
cd "$repo"
env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    timeout --kill-after=15s 1800s "$BF16_PY" "$repo/tools/conv_repeat/run.py" \
    --attempt "$attempt" --out "$root/result.json"
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$rev"
