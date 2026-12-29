#!/usr/bin/env bash
# CPU-only, 2-rank Gloo small-model contract on a verified idle node.
set -euo pipefail
: "${BF16_PY:?set shared BF16_PY to the pinned runtime python}"
: "${PYTEST_DEPS:?set PYTEST_DEPS to the isolated pytest installation}"
label=${1:?unique label required}
mode=${2:-accumulate}
[[ "$mode" == accumulate || "$mode" == param-only ]] || exit 64
[[ "$label" =~ ^[A-Za-z0-9._-]+$ ]] || exit 64
root=$(cd "$(dirname "$0")/../.." && pwd)
runtime=/tmp/qwen35-bf16-PXjBhe
log="$runtime/$label.log"
mkdir -p "$runtime"
exec 9>"$runtime/benchmark.lock"
flock -n 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 75
( set -o noclobber; : >"$log" )
exec >"$log" 2>&1
printf 'source_commit=%s utc=%s\n' "$(git -C "$root" rev-parse HEAD)" "$(date -uIs)"
test "$(git -C /tmp/qwen4-kickoff-megatron rev-parse HEAD)" = 5c5da125f91bad5503894347972bfd876f38e60d
cd "$root"
if [[ "$mode" == param-only ]]; then
    export Q35_HEAD_PARAM_ONLY_GA4_GATE=1
    selection=(-k param_only)
else
    export Q35_HEAD_RESIDENCY_GA4_GATE=1
    selection=(-k residency_ga4)
fi
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    PYTHONPATH="$root/src:/tmp/qwen4-kickoff-megatron:$PYTEST_DEPS" \
    "$BF16_PY" -m pytest -q -s --basetemp="/tmp/$label" tests/contract/test_qwen35_masked_head_residency.py "${selection[@]}"
