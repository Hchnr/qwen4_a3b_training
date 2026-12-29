#!/usr/bin/env bash
# 2-rank local real-head numeric gate; never auto-start training.
set -euo pipefail
archive=${1:?source tar required}
expected_sha=${2:?source SHA256 required}
label=${3:?unique label required}
[[ "$label" =~ ^[A-Za-z0-9._-]+$ && "$expected_sha" =~ ^[a-f0-9]{64}$ ]] || exit 64
: "${BF16_PY:?explicit pinned BF16_PY required}"
base=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
runtime=/tmp/qwen35-bf16-PXjBhe
run="$runtime/$label"
result="$base/results/$label"
fixture="$base/head-residency-real-step5-r01-ga4.pt"
fixture_sha=b8737e91c889e6e1f324ad61fd289688fd3bf1e5d07411b99ba2c5453b7d2515
mkdir -p "$runtime"
exec 9>"$runtime/benchmark.lock"
flock -n 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 75
test ! -e "$run" && test ! -e "$result"
mkdir -p "$run/src" "$run/gate"
exec >"$run/driver.log" 2>&1
finish() {
    train_status=$?; status=$train_status; trap - EXIT
    printf '%s\n' "$train_status" >"$run/train.exit"
    mkdir -p "$result" || status=74
    cp "$run/driver.log" "$run/train.exit" "$result/" || status=74
    cp -a "$run/gate" "$result/" || status=74
    printf '%s\n' "$status" >"$run/exit"
    printf '%s\n' "$status" >"$result/exit.tmp" && mv "$result/exit.tmp" "$result/exit" || status=74
    exit "$status"
}
trap finish EXIT
printf 'label=%s utc=%s host=%s source_sha256=%s\n' "$label" "$(date -uIs)" "$(hostname)" "$expected_sha"
check_cgroup_memory() {
    test -r /sys/fs/cgroup/memory.max && test -r /sys/fs/cgroup/memory.current || return 70
    local max current remaining
    max=$(cat /sys/fs/cgroup/memory.max)
    current=$(cat /sys/fs/cgroup/memory.current)
    [[ "$max" =~ ^[0-9]+$ && "$current" =~ ^[0-9]+$ ]] || return 70
    remaining=$((max-current))
    printf 'cgroup_memory_max=%s current=%s remaining=%s minimum_remaining=%s\n' "$max" "$current" "$remaining" 375809638400
    grep -E '^(anon|file|inactive_file|active_file|shmem) ' /sys/fs/cgroup/memory.stat || :
    cat /sys/fs/cgroup/memory.events
    # Host snapshots of two ranks and two lanes can exceed 160 GiB. This
    # conservative headroom is not a guarantee against other workloads.
    (( remaining >= 375809638400 )) || return 75
}
check_cgroup_memory
revision=$(git -C /tmp/qwen4-kickoff-megatron rev-parse HEAD)
printf 'megatron_revision=%s\n' "$revision"
test "$revision" = 5c5da125f91bad5503894347972bfd876f38e60d
"$BF16_PY" - <<'PY'
import importlib.metadata,json,torch
print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'te':importlib.metadata.version('transformer-engine')}))
PY
cp -- "$archive" "$run/src.tar"
printf '%s  %s\n' "$expected_sha" "$run/src.tar" | sha256sum -c -
tar -xf "$run/src.tar" -C "$run/src"
cp -- "$fixture" "$run/fixture.pt"
printf '%s  %s\n' "$fixture_sha" "$run/fixture.pt" | sha256sum -c -
# One 1.895 GiB real DCP head is read once from shared storage and staged locally.
"$BF16_PY" "$run/src/tools/head_residency_gate/stage_head.py" \
    --checkpoint "$base/init-recovered/iter_0000000" --output "$run/head.pt"
head_sha=$(sha256sum "$run/head.pt" | awk '{print $1}')
printf 'head_staged_sha256=%s\n' "$head_sha"
check_cgroup_memory
ulimit -n 65536
env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    -u PET_NNODES -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
    CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 \
    PYTHONPATH="/tmp/qwen4-kickoff-megatron:$run/src/src" \
    timeout --kill-after=15s 5400s "$BF16_PY" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
    "$run/src/tools/head_residency_gate/gpu_native_optimizer_gate.py" --head "$run/head.pt" --head-sha "$head_sha" \
    --fixture "$run/fixture.pt" --fixture-sha "$fixture_sha" --out "$run/gate" --updates 3
