#!/usr/bin/env bash
# Explicit, non-performance GPU diagnostic. Launch only after node and lock checks.
set -euo pipefail
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo=$(cd "$(dirname "$0")/.." && pwd)
label=${1:?unique label required}
case "$label" in *[!a-zA-Z0-9_-]*|'') exit 2;; esac
base=/tmp/qwen35-bf16-PXjBhe
local_run="$base/$label"
shared="$b/results/$label"
py="$b/runtime-recovery-1741/venv/bin/python"
mkdir -p "$base"
exec 9>"$base/benchmark.lock"
flock -n 9 || { echo 'benchmark lock busy'; exit 75; }
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || { echo 'GPU busy'; exit 75; }
test ! -e "$local_run" && test ! -e "$shared"
test -d /tmp/qwen4-kickoff-megatron && test -s "$b/init-recovered/latest_checkpointed_iteration.txt"
mkdir "$local_run" "$local_run/probe"
cd "$repo"
export PYTHONPATH="$b/causalconv-v170-torch212-sm90/site:$b/flashqla-source:/tmp/qwen4-kickoff-tilelang.RXWLxo:/tmp/qwen4-kickoff-megatron:$repo/src"
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR=/tmp/qwen35-bench/inductor-cache
export QWEN_SFT_TELEMETRY=1 PYTHONUNBUFFERED=1 QWEN35_FLASHQLA_METADATA_TRACE_DIR="$local_run/probe"
cfg=configs/run/qwen35_bf16_16128_g32_flashqla_metadata_diagnostic2.toml
"$py" - "$cfg" <<'PY'
import sys
from qwen_sft.config import load_run_settings
s = load_run_settings(sys.argv[1])
assert s.train.train_iters == 2 and s.train.fp8 is None and s.train.precision == 'bf16'
assert s.parallel.torch_fsdp2 and s.parallel.tp == 1 and s.train.gdn_flashqla
assert s.train.global_batch_size == 32 and s.train.micro_batch_size == 1 and s.sft.sequence_length == 16128
assert not s.train.optimizer_cpu_offload and s.train.packed_gdn_metadata
PY
port=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
pids=()
finish() {
    rc=$?
    trap - EXIT
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
    printf '%s\n' "$rc" >"$local_run/exit"
    mkdir "$shared"
    cp -a "$local_run/probe" "$shared/"
    cp "$local_run"/rank-*.log "$local_run/exit" "$shared/" 2>/dev/null || true
    if test -e "$local_run/summary.json"; then cp "$local_run/summary.json" "$shared/"; fi
    exit "$rc"
}
trap finish EXIT
printf 'start_utc=%s host=%s commit=%s label=%s\n' "$(date -uIs)" "$(hostname)" "$(git rev-parse HEAD)" "$label"
for ((i=0;i<8;i++)); do
 env -u PET_NNODES -u PET_NODE_RANK -u PET_NPROC_PER_NODE -u PET_MASTER_ADDR \
  RANK=$i LOCAL_RANK=$i LOCAL_WORLD_SIZE=8 WORLD_SIZE=8 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=$port GROUP_RANK=0 ROLE_WORLD_SIZE=8 \
  "$py" -u -m qwen_sft.train --config "$cfg" --init "$b/init-recovered" --out "$local_run/run" --no-checkpoint >"$local_run/rank-$i.log" 2>&1 &
 pids+=("$!")
done
remaining=8
while (( remaining > 0 )); do
    wait -n
    remaining=$((remaining - 1))
done
pids=()
"$py" tools/analyze_flashqla_metadata_probe.py "$local_run/probe" >"$local_run/summary.json"
printf 'end_utc=%s\n' "$(date -uIs)"
