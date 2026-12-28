#!/usr/bin/env bash
# Three-step diagnostics only. Raw per-rank snapshots stay on this node's /tmp.
set -euo pipefail
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
label="$1"
revision="$2"
config="$3"
python="$BF16_PY"
[[ "$label" =~ ^[[:alnum:]][[:alnum:]._-]*$ ]] || { echo "invalid label" >&2; exit 64; }
[[ "$revision" =~ ^[[:alnum:]_-]+$ ]] || { echo "invalid revision" >&2; exit 64; }
[[ "$config" =~ ^[[:alnum:]_-]+$ ]] || { echo "invalid config" >&2; exit 64; }
repo="$b/src-$revision"
root="/tmp/qwen35-bf16-PXjBhe/$label"
driver="$b/$label.driver"
test -x "$python"
test -s "$repo/configs/run/$config.toml"
test ! -e "$root"
test ! -L "$root"
test ! -e "$driver"
test ! -L "$driver"
mkdir -p /tmp/qwen35-bf16-PXjBhe
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
    echo 'Node has CUDA compute processes; refusing diagnostic.' >&2
    exit 75
fi
mkdir "$root"
finish() { rc=$?; trap - EXIT; printf '%s\n' "$rc" >"$root/exit"; exit "$rc"; }
trap finish EXIT
set -o noclobber
exec 8>"$driver"
set +o noclobber
exec >&8 2>&1
printf 'DIAGNOSTIC ONLY host=%s utc=%s source=%s config=%s\n' "$(hostname)" "$(date -uIs)" "$revision" "$config"
cd "$repo"
export PYTHONDONTWRITEBYTECODE=1
if [[ "$config" == qwen35_bf16_16128_pair_parity3_* ]]; then
    : "${QWEN35_GATE_GIT_REPO:?Set to a local repository containing the requested committed revision}"
    "$python" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
fi
export PYTHONPATH="$b/causalconv-v170-torch212-sm90/site:$b/flashqla-source:/tmp/qwen4-kickoff-tilelang.RXWLxo:/tmp/qwen4-kickoff-megatron:$repo/src"
export QWEN35_PARITY_DIR="$root/parity"
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export QWEN_SFT_TELEMETRY=1 QWEN_SFT_COMPILE_STATS=1 QWEN_SFT_LOADER_STATS=1
while IFS= read -r name; do
    case "$name" in PET_*|TORCHELASTIC_*) unset "$name";; esac
done < <(compgen -e)
port=$("$python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
pids=""
for ((i=0; i<8; i++)); do
    env -u PET_NNODES -u NODE_RANK -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE \
      -u MASTER_ADDR -u MASTER_PORT -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
      RANK="$i" LOCAL_RANK="$i" LOCAL_WORLD_SIZE=8 WORLD_SIZE=8 NODE_RANK=0 \
      MASTER_ADDR=127.0.0.1 MASTER_PORT="$port" GROUP_RANK=0 ROLE_WORLD_SIZE=8 \
      "$python" -u -m qwen_sft.train --config "configs/run/$config.toml" \
      --init "$b/init-recovered" --out "$root/run" --no-checkpoint >>"$root/train.log" 2>&1 &
    pids="$pids $!"
done
remaining=8
while (( remaining > 0 )); do
    if wait -n; then remaining=$((remaining-1)); else
        for pid in $pids; do
            parent=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d '[:space:]') || true
            if [[ "$parent" == "$$" ]]; then kill "$pid" 2>/dev/null || true; fi
        done
        wait || true
        echo 'Diagnostic training failed; inspect the preserved node-local log.'
        exit 1
    fi
done
for ((i=0; i<8; i++)); do
    printf -v rank '%05d' "$i"
    test -s "$root/parity/rank-$rank/complete.json"
    test -s "$root/run/trace/dp_rank_$rank.jsonl"
    if [[ "$config" == qwen35_bf16_16128_pair_parity3_* ]]; then
        test -s "$root/parity/pack-rank-$rank/complete.txt"
    fi
done
if [[ "$config" == qwen35_bf16_16128_pair_parity3_* ]]; then
    "$python" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
fi
if [[ ${QWEN35_PAIR_ISOLATION:-0} == 1 ]]; then
    echo 'PERTURBED ISOLATION DIAGNOSTIC: trace inputs were altered; never audit as training or performance.'
    exit 0
fi
"$python" "$repo/tools/audit_training_run.py" --run "$root/run" --out "$root/integrity.json"
"$python" - "$root/integrity.json" <<'PY'
import json
from pathlib import Path
import sys

assert json.loads(Path(sys.argv[1]).read_text())["status"] == "PASS"
PY
printf 'DIAGNOSTIC COMPLETE; node-local artifacts: %s\n' "$root"
