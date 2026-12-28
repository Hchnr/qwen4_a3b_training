#!/usr/bin/env bash
# Conditional 24-update performance screen; no parity capture or automatic promotion.
set -euo pipefail
revision=${1:?commit prefix required}
label=${2:?unique node-local attempt label required}
mode=${3:?baseline or paired required}
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$b/src-$revision"
: "${BF16_PY:?pinned shared runtime python required}"
: "${QWEN35_GATE_GIT_REPO:?isolated git repository required}"
case "$mode" in
  baseline) config=qwen35_bf16_16128_pair_fixed_pack_ffn4_baseline24 ;;
  paired) config=qwen35_bf16_16128_pair_fixed_pack_ffn4_validate24 ;;
  *) echo 'mode must be baseline or paired' >&2; exit 2 ;;
esac
[[ "$label" =~ ^[[:alnum:]][[:alnum:]._-]*$ && -x "$BF16_PY" && -f "$repo/configs/run/$config.toml" ]] || exit 2
local_run="/tmp/qwen35-bf16-PXjBhe/$label"
results="$b/results/$label"
driver="$b/$label.driver"
for target in "$local_run" "$results" "$driver" "$b/$label-longer-audit"; do
  [[ ! -e "$target" && ! -L "$target" ]] || { echo "output already exists: $target" >&2; exit 2; }
done
mkdir -p /tmp/qwen35-bf16-PXjBhe "$b/results"
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9 || { echo 'benchmark lock held' >&2; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  echo 'GPU compute process found; refusing run' >&2; exit 75
fi
mkdir "$local_run" "$results"
set -o noclobber
exec 8>"$driver"
set +o noclobber
exec >&8 2>&1
finish() {
  local rc=$?
  trap - EXIT
  [[ ! -f "$local_run/train.log" ]] || cp -- "$local_run/train.log" "$results/train.log"
  [[ ! -f "$local_run/exit" ]] || cp -- "$local_run/exit" "$results/train.exit"
  [[ ! -d "$local_run/run/trace" ]] || cp -a -- "$local_run/run/trace" "$results/trace"
  printf '%s\n' "$rc" > "$results/supervisor.exit"
  exit "$rc"
}
trap finish EXIT
printf 'CONDITIONAL PERFORMANCE SCREEN host=%s pid=%s UTC=%s source=%s recipe=%s\n' "$(hostname)" "$$" "$(date -uIs)" "$revision" "$config"
printf '%s\n' 'Numerical equivalence gate is inconclusive; this run does not prove correctness.'
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset QWEN35_PARITY_DIR QWEN35_PAIR_ISOLATION QWEN35_PAIR_CAPTURE QWEN35_DETERMINISTIC_DIAG NVTE_EXT_MARGIN_SM
while IFS= read -r name; do case "$name" in PET_*|TORCHELASTIC_*) unset "$name";; esac; done < <(compgen -e)
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
test -s "$b/init-recovered/latest_checkpointed_iteration.txt"
test "$(git -C "$b/flashqla-source" rev-parse HEAD)" = 096bcfc8606d107c88e8b8993a26e199622a32d9
export PYTHONPATH="$b/causalconv-v170-torch212-sm90/site:$b/flashqla-source:/tmp/qwen4-kickoff-tilelang.RXWLxo:/tmp/qwen4-kickoff-megatron:$repo:$repo/src"
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR=/tmp/qwen35-bench/inductor-cache
export QWEN_SFT_TELEMETRY=1 QWEN_SFT_COMPILE_STATS=1 QWEN_SFT_LOADER_STATS=1
cd "$repo"
"$BF16_PY" - "$config" "$mode" <<'PY'
from qwen_sft.config import load_run_settings
import sys
s=load_run_settings('configs/run/'+sys.argv[1]+'.toml')
paired=sys.argv[2]=='paired'
assert s.train.pair_fixed_packs is paired and s.train.micro_batch_size == (2 if paired else 1)
assert s.gradient_accumulation(8) == (2 if paired else 4)
assert s.train.global_batch_size == 32 and s.train.train_iters == 24 and s.sft.sequence_length == 16128
assert s.train.decoder_retain_mlp_layers == 4 and not s.train.gdn_core_recompute_positions
assert s.train.fp8 is None and s.train.precision == 'bf16' and not s.train.optimizer_cpu_offload
assert s.parallel.torch_fsdp2 and s.model.is_qwen35 and s.model.trainable == 'all'
print('configuration preflight PASS',flush=True)
PY
port=$("$BF16_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
pids=()
for ((i=0;i<8;i++)); do
  env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u LOCAL_WORLD_SIZE -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    RANK="$i" LOCAL_RANK="$i" LOCAL_WORLD_SIZE=8 WORLD_SIZE=8 NODE_RANK=0 GROUP_RANK=0 ROLE_WORLD_SIZE=8 MASTER_ADDR=127.0.0.1 MASTER_PORT="$port" \
    timeout --kill-after=15s 1800s "$BF16_PY" -u -m qwen_sft.train --config "configs/run/$config.toml" \
    --init "$b/init-recovered" --out "$local_run/run" --no-checkpoint >> "$local_run/train.log" 2>&1 &
  pids+=("$!")
done
printf 'rank_wrapper_pids=%s\n' "${pids[*]}"
remaining=8
while (( remaining > 0 )); do
  if wait -n; then remaining=$((remaining-1)); else
    for pid in "${pids[@]}"; do
      parent=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d '[:space:]') || true
      [[ "$parent" != "$$" ]] || kill -TERM "$pid" 2>/dev/null || true
    done
    wait || true
    printf '1\n' > "$local_run/exit"
    echo 'training process failed; no performance result' >&2
    exit 1
  fi
done
printf '0\n' > "$local_run/exit"
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
"$BF16_PY" "$repo/tools/compare_performance.py" --run "$label" "$local_run/run" "$local_run/train.log" \
  --warmup-steps 4 --peak-bf16-tflops 989.4 --out "$local_run/performance.json"
"$BF16_PY" "$repo/tools/audit_training_run.py" --run "$local_run/run" --out "$results/integrity.json"
QWEN35_AUDIT_BASE="$b" QWEN35_AUDIT_CURRENT_ANALYZER=1 "$BF16_PY" "$repo/tools/audit_fixed_longer.py" "$label"
cp "$local_run/performance.json" "$local_run/run/run_config.json" "$local_run/run/telemetry/steps.jsonl" "$results/"
printf 'SCREEN COMPLETE: integrity and original-pack FLOP audit passed; numerical equivalence remains inconclusive.\n'
