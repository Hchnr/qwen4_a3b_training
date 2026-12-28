#!/usr/bin/env bash
# Run on the target GPU host. Keeps the shared training lock for the entire gate.
set -euo pipefail
: "${LABEL:?unique job label required}" "${WORKTREE:?immutable worktree snapshot required}"
B=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
PY="$B/runtime-recovery-1741/venv/bin/python"
OUT="/tmp/qwen35-bf16-PXjBhe/$LABEL"
mkdir -p /tmp/qwen35-bf16-PXjBhe
mkdir "$OUT" || { echo 'label already exists; refusing to overwrite'; exit 73; }
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9 || { echo 'benchmark lock unavailable'; exit 75; }
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
  echo 'GPU compute process present'; exit 75
fi
printf 'label=%s pid=%s start_utc=%s log_dir=%s\n' "$LABEL" "$$" "$(date -u -Iseconds)" "$OUT"
env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    -u PET_NNODES -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
    CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="/tmp/qwen4-kickoff-megatron:$WORKTREE/src" \
    "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
    "$WORKTREE/tools/vision_dedup_gate/gate.py" \
    --config "$B/src-863ee4b/configs/run/qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_validate24.toml" \
    --checkpoint "$B/init-recovered/iter_0000000" \
    --fixture /share-mixed/project/eai_pwm/home/hcr/tmp/q35-vision-dedup-analysis-1229/real-r0-step5-mb0.pt \
    --output "$OUT" --updates 3
