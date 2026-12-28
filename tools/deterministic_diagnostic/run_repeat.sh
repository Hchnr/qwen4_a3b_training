#!/usr/bin/env bash
# Two strict-flag full-model runs. Never run if the shared node is occupied.
set -euo pipefail
revision=${1:?commit required}
prefix=${2:?new label prefix required}
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$b/src-$revision"
: "${BF16_PY:?shared pinned Python required}"
: "${QWEN35_GATE_GIT_REPO:?isolated Git worktree required}"
[[ "$prefix" =~ ^[[:alnum:]][[:alnum:]._-]*$ ]] || exit 2
for suffix in a b; do
 label="$prefix-$suffix"
 [[ ! -e "/tmp/qwen35-bf16-PXjBhe/$label" && ! -L "/tmp/qwen35-bf16-PXjBhe/$label" \
    && ! -e "$b/$label.driver" && ! -L "$b/$label.driver" ]] || exit 2
done
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 QWEN35_DETERMINISTIC_DIAG=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset NVTE_EXT_MARGIN_SM FLA_TILELANG
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
for suffix in a b; do
 label="$prefix-$suffix"
 printf 'Starting %s at %s\n' "$label" "$(date -uIs)"
 env -u QWEN35_PAIR_ISOLATION bash "$repo/tools/run_full_model_parity.sh" \
   "$label" "$revision" qwen35_bf16_16128_pair_parity3_baseline
 [[ "$(cat "/tmp/qwen35-bf16-PXjBhe/$label/exit")" == 0 ]] || exit 1
 printf 'Completed %s at %s\n' "$label" "$(date -uIs)"
done
