#!/usr/bin/env bash
# Two 3-step full-model diagnostics; output is not performance or correctness acceptance.
set -euo pipefail
revision=${1:?commit required}
prefix=${2:?new label prefix required}
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$b/src-$revision"
: "${BF16_PY:?shared pinned Python required}"
: "${QWEN35_GATE_GIT_REPO:?isolated Git worktree required}"
[[ "$revision" =~ ^[0-9a-f]{40}$ && "$prefix" =~ ^[[:alnum:]][[:alnum:]._-]*$ ]] || exit 2
for suffix in a b; do
 label="$prefix-$suffix"
 [[ ! -e "/tmp/qwen35-bf16-PXjBhe/$label" && ! -L "/tmp/qwen35-bf16-PXjBhe/$label" \
    && ! -e "$b/$label.driver" && ! -L "$b/$label.driver" ]] || exit 2
done
# Set once, before Python/rank launch; no process mutates environment during training.
export PYTHONDONTWRITEBYTECODE=1 QWEN35_CONV_DETERMINISTIC_DIAG=1 CAUSAL_CONV1D_DETERMINISTIC=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset QWEN35_DETERMINISTIC_DIAG CUBLAS_WORKSPACE_CONFIG NVTE_EXT_MARGIN_SM FLA_TILELANG QWEN35_PAIR_ISOLATION
conv="$b/causalconv-v170-torch212-sm90/site/causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so"
printf '%s  %s\n' 1b357eac8a9f5925bfda09f60d8c8d334281740be548030ffe3de71320752410 "$conv" | sha256sum --check --status
PYTHONPATH="$b/causalconv-v170-torch212-sm90/site" "$BF16_PY" - "$conv" <<'PYCODE'
import os, pathlib, sys
import torch
import causal_conv1d_cuda
assert pathlib.Path(causal_conv1d_cuda.__file__).resolve() == pathlib.Path(sys.argv[1]).resolve()
assert os.environ['CAUSAL_CONV1D_DETERMINISTIC'] == '1'
assert not torch.are_deterministic_algorithms_enabled()
assert not torch.cuda.is_initialized()
print('Preflight: extension', causal_conv1d_cuda.__file__, 'torch global deterministic=false', flush=True)
PYCODE
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
for suffix in a b; do
 label="$prefix-$suffix"
 printf 'Starting %s at %s, causal-conv deterministic=1, torch global deterministic must be false\n' "$label" "$(date -uIs)"
 bash "$repo/tools/run_full_model_parity.sh" "$label" "$revision" qwen35_bf16_16128_pair_parity3_baseline
 [[ "$(cat "/tmp/qwen35-bf16-PXjBhe/$label/exit")" == 0 ]] || exit 1
 printf 'Completed %s at %s\n' "$label" "$(date -uIs)"
done
