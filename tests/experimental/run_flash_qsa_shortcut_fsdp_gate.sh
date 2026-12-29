#!/usr/bin/env bash
# Own GPU0/1 on a single isolated node; never run beside a 16-GPU job.
set -euo pipefail
if [ "$#" -ne 2 ]; then echo 'usage: runner SOURCE_ROOT OUTPUT_DIR' >&2; exit 2; fi
root=$(realpath -e "$1")
out=$2
case "$out" in /tmp/*) ;; *) echo 'output must be local /tmp' >&2; exit 2 ;; esac
[ ! -e "$out" ] || { echo 'output already exists' >&2; exit 2; }
mkdir -m 700 "$out"
exec 8>/tmp/qwen-selective-gpu0.lock
flock -n 8 || { echo 'GPU0 lock busy' >&2; exit 2; }
exec 9>/tmp/qwen-selective-gpu1.lock
flock -n 9 || { echo 'GPU1 lock busy' >&2; exit 2; }
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]; then
    echo 'GPU compute-apps present; refusing to start' >&2; exit 2
fi
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits > "$out/gpu-before.csv"
awk -F, 'NR<=2 && ($1+0>8 || $2+0!=0) {exit 1}' "$out/gpu-before.csv" || { echo 'GPU0/1 not empty' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$root/src:/tmp/qwen4-kickoff-megatron" PYTHONDONTWRITEBYTECODE=1
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
for mode in normal replay; do
    extra=()
    if [ "$mode" = replay ]; then extra=(--replay); fi
    mkdir "$out/$mode"
    taskset -c 0-31 "$python" -m torch.distributed.run --nnodes=1 --nproc-per-node=2 \
      --master-addr=127.0.0.1 --master-port=29591 --max-restarts=0 \
      "$root/tests/experimental/flash_qsa_shortcut_fsdp_gate.py" \
      --output "$out/$mode" "${extra[@]}" > "$out/$mode.log" 2>&1
    "$python" - "$out/$mode" "$mode" <<'PY'
import json,sys
from pathlib import Path
root,mode=Path(sys.argv[1]),sys.argv[2]
rows=[json.loads((root/f'rank{r}.json').read_text()) for r in range(2)]
if any(x['rank'] != r or x['world_size'] != 2 or x['status'] != 'LOCAL_PASS'
       or x['replay'] != (mode == 'replay') for r,x in enumerate(rows)):
    raise SystemExit('missing rank, mode or local pass')
print(f'{mode}: BOTH_RANKS_PASS')
PY
done
echo 'BOTH_CASES_PASS' > "$out/result"
