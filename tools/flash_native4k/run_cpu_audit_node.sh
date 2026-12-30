#!/usr/bin/env bash
# Run only after live training has finished. Same immutable checkout on both nodes.
# Outputs must be node-local; collect rank00..15 into one directory afterwards.
set -euo pipefail
if [ "$#" != 6 ]; then
  echo "usage: $0 NODE(0|1) MASTER_HOST PORT CONFIG OUTPUT_LOCAL_DIR STEPS" >&2
  exit 2
fi
node=$1 master=$2 port=$3 config=$4 out=$5 steps=$6
case "$node" in 0|1) ;; *) exit 2 ;; esac
[[ $port =~ ^[0-9]+$ && $port -ge 1024 && $port -le 65535 ]] || exit 2
case "$out" in /tmp/*) ;; *) echo 'output must be node-local /tmp' >&2; exit 2 ;; esac
[[ $steps =~ ^[0-9]+$ && $steps -ge 1 && $steps -le 60 ]] || exit 2
[ ! -e "$out" ] || { echo 'output already exists' >&2; exit 2; }
mkdir -m 700 "$out"
root=$(cd "$(dirname "$0")/../.." && pwd)
python=${FLASH_NATIVE4K_PYTHON:?set FLASH_NATIVE4K_PYTHON to the pinned runtime python}
: "${QWEN_FLASH_AUDIT_SESSION:?set a fresh common audit session on both nodes and phases}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/src:${FLASH_MEGATRON_CHECKOUT:?set FLASH_MEGATRON_CHECKOUT}"
exec "$python" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
  --node-rank="$node" --master-addr="$master" --master-port="$port" --max-restarts=0 \
  "$root/tools/flash_native4k/audit_data.py" --config "$config" --output "$out" --steps "$steps" \
  --audit-session "$QWEN_FLASH_AUDIT_SESSION"
