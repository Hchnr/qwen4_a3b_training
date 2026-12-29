#!/usr/bin/env bash
# Usage: BF16_PY=<shared venv python> bash run_on_node.sh <source.tar> <sha256> <unique-label> [small|full] [3|27] [prior-label|-] [strict|diagnostic]
# Two-GPU diagnostic only; no benchmark. Call on a verified idle node.
set -euo pipefail

archive=${1:?source archive required}
expected_sha=${2:?source archive sha256 required}
label=${3:?unique label required}
layout=${4:-small}
layers=${5:-3}
prior=${6:-}
mode=${7:-strict}
[[ "$label" =~ ^[A-Za-z0-9._-]+$ && "$expected_sha" =~ ^[a-f0-9]{64}$ ]] || exit 64
[[ "$layout" == small || "$layout" == full ]] && [[ "$layers" == 3 || "$layers" == 27 ]] || exit 64
[[ "$mode" == strict || "$mode" == diagnostic ]] || exit 64
if [[ "$layers" == 27 && "$layout" != full ]]; then exit 64; fi
if [[ "$mode" == diagnostic && ( "$layout" != small || "$layers" != 3 ) ]]; then exit 64; fi
: "${BF16_PY:?explicit shared BF16_PY required}"
base=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
runtime=/tmp/qwen35-bf16-PXjBhe
local_run=$runtime/$label
results=$base/results/$label
fixture=$base/../q35-vision-dedup-analysis-1229/real-r0-step5-mb0.pt
fixture_sha=02d61ed41764b13f8f40dfa9620c8ce40bf43b07ccec9b4aa625adae82a12634
mkdir -p "$runtime"
exec 9>"$runtime/benchmark.lock"
flock -n 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 75
test ! -e "$local_run" && test ! -e "$results"
mkdir "$local_run"
exec >"$local_run/driver.log" 2>&1
finish() {
    train_status=$?
    status=$train_status
    trap - EXIT
    printf '%s\n' "$train_status" >"$local_run/train.exit"
    mkdir -p "$results" || status=74
    cp "$local_run/driver.log" "$local_run/train.exit" "$results/" || status=74
    if [[ -d "$local_run/gate" ]]; then cp -a "$local_run/gate" "$results/" || status=74; fi
    printf '%s\n' "$status" >"$local_run/exit"
    # Publish the supervisor status last; a partial copy must not look complete.
    printf '%s\n' "$status" >"$results/exit.tmp" && mv "$results/exit.tmp" "$results/exit" || status=74
    exit "$status"
}
trap finish EXIT
printf 'label=%s utc=%s host=%s\nsource=%s sha256=%s\n' "$label" "$(date -uIs)" "$(hostname)" "$archive" "$expected_sha"
test -x "$BF16_PY" && test -d /tmp/qwen4-kickoff-megatron && test -s "$fixture"
megatron=/tmp/qwen4-kickoff-megatron
revision=$(git -C "$megatron" rev-parse HEAD)
printf 'megatron_revision=%s\n' "$revision"
test "$revision" = 5c5da125f91bad5503894347972bfd876f38e60d
sha256sum "$megatron/megatron/bridge/models/qwen/qwen3/modeling/transformer_block.py" \
          "$megatron/megatron/core/tensor_parallel/random.py" \
          "$megatron/megatron/core/activation_policy/recompute/checkpointing.py"
"$BF16_PY" - <<'PY'
import hashlib, importlib.metadata, json, pathlib, torch
import transformer_engine
import transformer_engine_torch
root=pathlib.Path(transformer_engine.__file__).parent
paths=[root/'pytorch/csrc/extensions/attention.cpp', pathlib.Path(transformer_engine_torch.__file__)]
print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,
                  'transformer_engine':importlib.metadata.version('transformer-engine'),
                  'te_files_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}))
PY
cp -- "$archive" "$local_run/source.tar"
printf '%s  %s\n' "$expected_sha" "$local_run/source.tar" | sha256sum -c -
cp -- "$fixture" "$local_run/fixture.pt"
printf '%s  %s\n' "$fixture_sha" "$local_run/fixture.pt" | sha256sum -c -
mkdir "$local_run/src" "$local_run/gate"
tar -xf "$local_run/source.tar" -C "$local_run/src"
source_root=$local_run/src
config=$source_root/configs/run/qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_vgroup3_validate24.toml
test -s "$config" && test -s "$source_root/tools/vision_group_recompute_gate/gate.py"
if [[ "$layout" == full ]]; then
    [[ "$prior" =~ ^[A-Za-z0-9._-]+$ ]] || exit 64
    prior_layout=small
    [[ "$layers" == 27 ]] && prior_layout=full
    "$BF16_PY" "$source_root/tools/vision_group_recompute_gate/prior.py" \
        "$base/results/$prior" "$expected_sha" "$fixture_sha" "$prior_layout"
fi
ulimit -n 65536
limit=1800s
extra=()
if [[ "$layers" == 27 || "$mode" == diagnostic ]]; then limit=3600s; fi
if [[ "$mode" == diagnostic ]]; then extra=(--diagnostic --seeds 143 144 145); fi
env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    -u PET_NNODES -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
    CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 Q35_GATE_ARCHIVE_SHA="$expected_sha" \
    PYTHONPATH="/tmp/qwen4-kickoff-megatron:$source_root/src" \
    timeout --kill-after=15s "$limit" "$BF16_PY" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
    "$source_root/tools/vision_group_recompute_gate/gate.py" --config "$config" \
    --checkpoint "$base/init-recovered/iter_0000000" --fixture "$local_run/fixture.pt" \
    --fixture-sha256 "$fixture_sha" --scratch "$local_run/gate" --updates 3 --layout "$layout" --layers "$layers" "${extra[@]}"
