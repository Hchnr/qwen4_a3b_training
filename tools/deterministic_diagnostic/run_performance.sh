#!/usr/bin/env bash
# Single same-recipe OFF or ON 24-step run. No parity capture in performance.
set -euo pipefail
revision=${1:?commit required}
label=${2:?new label required}
mode=${3:?mode must be off or on}
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$b/src-$revision"
root="/tmp/qwen35-bf16-PXjBhe/$label"
: "${BF16_PY:?shared pinned Python required}"
: "${QWEN35_GATE_GIT_REPO:?isolated Git worktree required}"
[[ "$label" =~ ^[[:alnum:]][[:alnum:]._-]*$ && ( "$mode" == off || "$mode" == on ) ]] || exit 2
[[ -z ${QWEN35_PARITY_DIR:-} && -z ${QWEN35_PAIR_ISOLATION:-} && -z ${QWEN35_PAIR_CAPTURE:-} ]] || { echo 'diagnostic capture environment must be unset' >&2; exit 2; }
[[ ! -e "$root" && ! -L "$root" && -d "$repo" && -x "$BF16_PY" ]] || exit 2
mkdir -p /tmp/qwen35-bf16-PXjBhe
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9 || { echo 'benchmark lock held' >&2; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
 echo 'GPU compute process found; refusing performance run' >&2; exit 75
fi
mkdir "$root"
finish(){ rc=$?; trap - EXIT; printf '%s\n' "$rc" >"$root/exit"; exit "$rc"; }
trap finish EXIT
exec >"$root/driver.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset NVTE_EXT_MARGIN_SM FLA_TILELANG
if [[ "$mode" == on ]]; then export QWEN35_DETERMINISTIC_DIAG=1; else unset QWEN35_DETERMINISTIC_DIAG; fi
export PYTHONPATH="$b/causalconv-v170-torch212-sm90/site:$b/flashqla-source:/tmp/qwen4-kickoff-tilelang.RXWLxo:/tmp/qwen4-kickoff-megatron:$repo/src"
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR=/tmp/qwen35-bench/inductor-cache
export QWEN_SFT_TELEMETRY=1 QWEN_SFT_COMPILE_STATS=1 QWEN_SFT_LOADER_STATS=1
while IFS= read -r name; do case "$name" in PET_*|TORCHELASTIC_*) unset "$name";; esac; done < <(compgen -e)
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
printf 'host=%s mode=%s source=%s workspace=%s utc=%s\n' "$(hostname)" "$mode" "$revision" "$CUBLAS_WORKSPACE_CONFIG" "$(date -uIs)"
cd "$repo"
ulimit -n 65536
port=$("$BF16_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
pids=()
for ((i=0; i<8; i++)); do
 env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u LOCAL_WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
   RANK="$i" LOCAL_RANK="$i" LOCAL_WORLD_SIZE=8 WORLD_SIZE=8 NODE_RANK=0 GROUP_RANK=0 ROLE_WORLD_SIZE=8 \
   MASTER_ADDR=127.0.0.1 MASTER_PORT="$port" "$BF16_PY" -u -m qwen_sft.train \
   --config configs/run/qwen35_bf16_16128_g32_flashqla_core19_compact_lrope_visionstack_headag_validate24.toml \
   --init "$b/init-recovered" --out "$root/run" --no-checkpoint >>"$root/train.log" 2>&1 &
 pids+=("$!")
done
remaining=8
while (( remaining > 0 )); do
 if wait -n; then remaining=$((remaining-1)); else
   for pid in "${pids[@]}"; do
     parent=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d '[:space:]') || true
     [[ "$parent" != "$$" ]] || kill "$pid" 2>/dev/null || true
   done
   wait || true
   echo 'training failed; retain logs and diagnose unsupported operation' >&2
   exit 1
 fi
done
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
"$BF16_PY" "$repo/tools/audit_training_run.py" --run "$root/run" --out "$root/integrity.json"
"$BF16_PY" - "$root/run/run_config.json" "$root/integrity.json" "$mode" <<'PY'
import json,sys
cfg=json.load(open(sys.argv[1])); audit=json.load(open(sys.argv[2])); expected=sys.argv[3]=='on'
if audit['status']!='PASS' or cfg['diagnostic_torch_deterministic']!=expected or cfg['diagnostic_cublas_workspace_config']!=':4096:8':
    raise SystemExit('integrity or diagnostic setting mismatch')
PY
"$BF16_PY" "$repo/tools/compare_performance.py" --run "$label" "$root/run" "$root/train.log" \
 --warmup-steps 4 --peak-bf16-tflops 989.4 --out "$root/performance.json"
QWEN35_AUDIT_BASE="$b" QWEN35_AUDIT_NODES=/tmp/qwen35-bf16-PXjBhe \
 "$BF16_PY" "$repo/tools/audit_fixed_longer.py" "$label"
echo 'Performance run complete; compare only after a same-node same-data OFF/ON pair.'
