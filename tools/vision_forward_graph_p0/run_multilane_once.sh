#!/usr/bin/env bash
# Explicitly coordinated disposable diagnostic, never a training launcher.
set -euo pipefail
if [[ $# -ne 2 ]]; then echo 'usage: run_multilane_once.sh SEED UNIQUE_LABEL' >&2; exit 64; fi
seed=$1
label=$2
[[ "$seed" =~ ^[0-9]{1,9}$ && "$label" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo 'invalid seed or label' >&2; exit 64; }
: "${QWEN_GROUP_ARCHIVE:?absolute path to pinned source archive required}"
: "${QWEN_GROUP_SHA256:?pinned archive SHA256 required}"
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
out="$b/runtime-recovery-1741/grouped-multilane-$label"
mkdir "$out"
finish(){ status=$?; printf '%s\n' "$status" >"$out/exit"; }
trap finish EXIT
exec >"$out/gate.log" 2>&1
printf 'host=%s start_utc=%s seed=%s label=%s\n' "$(hostname)" "$(date -u +%FT%TZ)" "$seed" "$label"
printf 'shared_nfs_context=%s\n' "${QWEN_GROUP_NFS_CONTEXT:-not_recorded}"
printf 'instrumented diagnostic; no throughput or automatic numerical PASS\n'
mkdir -p /tmp/qwen35-bf16-PXjBhe
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9 || { echo 'benchmark lock busy'; exit 75; }
if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]; then echo 'GPU occupied'; exit 75; fi
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
printf '%s  %s\n' "$QWEN_GROUP_SHA256" "$QWEN_GROUP_ARCHIVE" | sha256sum -c -
snapshot=$(mktemp -d /tmp/qwen35-multilane.XXXXXX)
tar -xf "$QWEN_GROUP_ARCHIVE" -C "$snapshot"
cmp "$0" "$snapshot/tools/vision_forward_graph_p0/run_multilane_once.sh" || { echo 'launcher differs from pinned archive'; exit 74; }
chmod -R a-w "$snapshot"
printf '%s\n' "$snapshot" >"$out/snapshot"
cd "$snapshot"
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PET_NNODES NODE_RANK GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$snapshot/src:/tmp/qwen4-kickoff-megatron" QWEN35_BENCH_BASE="$b"
py="$b/runtime-recovery-1741/venv/bin/python"
timeout --kill-after=15s 1800s "$py" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
  tools/vision_forward_graph_p0/real_te_grouped_multilane.py \
  --config "$snapshot/configs/run/qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_validate24.toml" \
  --checkpoint "$b/init-recovered/iter_0000000" --layers 3 --updates 3 --seed "$seed" --output "$out/metrics"
"$py" tools/vision_forward_graph_p0/audit_multilane.py "$out/metrics" "$seed"
