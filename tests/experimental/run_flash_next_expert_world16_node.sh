#!/usr/bin/env bash
# One node and one phase only. Coordinator starts identical phases on both
# nodes; it must verify BOTH baseline exits before starting either placed job.
# This launcher never retries and never writes model checkpoints.
set -euo pipefail
: "${FLASH_WORLD16_BUNDLE:?set staged node-local bundle under /tmp}"
: "${FLASH_WORLD16_PROOF_SHA256:?set expected synthetic proof sha256}"
: "${FLASH_WORLD16_PHASE:?set baseline or placed}"
: "${FLASH_WORLD16_NODE_RANK:?set 0 or 1}"
: "${FLASH_WORLD16_MASTER_ADDR:?set master IP}"
: "${FLASH_WORLD16_MASTER_PORT:?set rendezvous port}"
case "$FLASH_WORLD16_PHASE" in baseline|placed) ;; *) echo 'invalid phase' >&2; exit 2;; esac
case "$FLASH_WORLD16_NODE_RANK" in 0|1) ;; *) echo 'invalid node rank' >&2; exit 2;; esac
case "$FLASH_WORLD16_MASTER_PORT" in *[!0-9]*|'') echo 'invalid port' >&2; exit 2;; esac
[[ "$FLASH_WORLD16_MASTER_ADDR" =~ ^[A-Za-z0-9.:-]+$ ]] || { echo 'invalid master address' >&2; exit 2; }
(( FLASH_WORLD16_MASTER_PORT >= 1024 && FLASH_WORLD16_MASTER_PORT <= 65535 )) || exit 2
bundle=$(realpath -e "$FLASH_WORLD16_BUNDLE")
[[ "$bundle" == /tmp/* && -d "$bundle" ]] || { echo 'bundle must be node-local /tmp' >&2; exit 2; }
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
megatron=/tmp/qwen4-kickoff-megatron
"$python" "$bundle/flash_next_expert_world16_bundle.py" verify --bundle "$bundle" \
  --proof-sha256 "$FLASH_WORLD16_PROOF_SHA256" --megatron "$megatron"
# Distinct GPU locks are held for the whole phase, before checking device state.
exec 9>/tmp/qwen-flash-next-gpu01.lock
exec 8>/tmp/qwen-flash-next-gpu23.lock
exec 7>/tmp/qwen-flash-next-gpu45.lock
exec 6>/tmp/qwen-flash-next-gpu67.lock
flock -n 9 && flock -n 8 && flock -n 7 && flock -n 6 || { echo 'GPU lock busy' >&2; exit 75; }
for gpu in {0..7}; do
  state=$(nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  awk -F, '$1+0==0 && $2+0==0 {ok=1} END {exit !ok}' <<< "$state" || { echo "GPU $gpu busy" >&2; exit 3; }
  apps=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  test -z "$apps" || { echo "GPU $gpu has a compute app" >&2; exit 3; }
done
available_kib=$(df -Pk "$bundle" | awk 'NR==2 {print $4}')
(( available_kib >= 10485760 )) || { echo 'less than 10 GiB local storage available' >&2; exit 2; }
phase_dir="$bundle/node${FLASH_WORLD16_NODE_RANK}_${FLASH_WORLD16_PHASE}"
if [[ "$FLASH_WORLD16_PHASE" == placed ]]; then
  baseline_exit="$bundle/node${FLASH_WORLD16_NODE_RANK}_baseline/exit"
  [[ -f "$baseline_exit" && "$(cat "$baseline_exit")" == 0 ]] || {
    echo 'local baseline has not exited successfully' >&2; exit 2;
  }
fi
mkdir -m 700 "$phase_dir"  # unique phase; refuses accidental repeated start
mkdir -p "$bundle/out"
printf 'node=%s phase=%s utc=%s\n' "$FLASH_WORLD16_NODE_RANK" "$FLASH_WORLD16_PHASE" "$(date -u +%FT%TZ)" > "$phase_dir/start.txt"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv > "$phase_dir/gpu-before.csv"
cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max > "$phase_dir/cgroup-memory.txt" 2>/dev/null || true
cat /proc/pressure/memory > "$phase_dir/memory-psi.txt" 2>/dev/null || true
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$bundle/src:$megatron" FLASH_TINY_RUN="$bundle/out"
export FLASH_PLACEMENT_MODE="$FLASH_WORLD16_PHASE" FLASH_PLACEMENT_FILE="$bundle/layout.json"
FLASH_PLACEMENT_SHA=$(sha256sum "$FLASH_PLACEMENT_FILE" | awk '{print $1}')
export FLASH_PLACEMENT_SHA
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT || true
unset QWEN_FLASH_MFU_WINDOW QWEN_FLASH_MFU_SESSION QWEN_FLASH_MFU_INTERVAL || true
for key in ${!PET_@} ${!TORCHELASTIC_@}; do unset "$key"; done
ulimit -c 0
set +e
timeout --kill-after=15s 900s "$python" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
  --node-rank="$FLASH_WORLD16_NODE_RANK" --master-addr="$FLASH_WORLD16_MASTER_ADDR" \
  --master-port="$FLASH_WORLD16_MASTER_PORT" --max-restarts=0 \
  "$bundle/flash_next_placement_world16_probe.py" > "$phase_dir/train.log" 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > "$phase_dir/exit"
date -u +%FT%TZ > "$phase_dir/end.txt"
# Do not query NVML on the trainer's completion path. A previously observed
# nvidia-smi D-state can otherwise prevent the launcher from returning after
# the authoritative exit is already written. Inspect device state separately.
exit "$rc"
