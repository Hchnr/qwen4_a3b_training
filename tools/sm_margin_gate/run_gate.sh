#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/tools/sm_margin_gate/clean_env.sh"
make_torchrun_unset_args
python=${BF16_PY:?Set BF16_PY to the pinned runtime venv python}
out=${1:?Provide a new absolute output directory under /tmp}
[[ "$out" == /tmp/* && ! -e "$out" ]] || { echo 'output must be a nonexistent directory under /tmp' >&2; exit 2; }
mkdir -p "$out"
exec > >(tee "$out/driver.log") 2>&1
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9 || { echo 'another benchmark owns the GPU lock'; exit 2; }
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo 'GPUs occupied; aborting without starting'; exit 2; }
free_kb=$(df -Pk "$out" | awk 'NR==2 {print $4}')
(( free_kb > 250000000 )) || { echo 'need >250 GB free for full tensor artifacts'; exit 2; }
trap 'status=$?; printf "%s\n" "$status" > "$out/driver.exit"' EXIT
c++ -shared -fPIC -I/usr/local/cuda/include "$repo/tools/sm_margin_gate/trace_sm_target.c" -ldl -o "$out/trace.so"
nm -D "$out/trace.so" | grep -q ' T cublasLtMatmulDescSetAttribute$'
git -C "$repo" rev-parse HEAD
printf 'host=%s driver_pid=%s parent_pid=%s python=%s output=%s\n' "$(hostname)" "$$" "$PPID" "$python" "$out"
ps -o pid=,ppid=,pgid=,args= -p "$$"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
for lane in baseline_a baseline_b margin8; do
  echo "$(date -u +%FT%TZ) starting $lane"
  if [[ "$lane" == margin8 ]]; then margin=(NVTE_EXT_MARGIN_SM=8); else margin=(); fi
  printf 'lane=%s margin=%s nnodes=1 node_rank=0 nproc=2 timeout_s=3600\n' "$lane" "${margin[*]:-unset}"
  env "${torchrun_unset_args[@]}" \
      CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 LD_PRELOAD="$out/trace.so" "${margin[@]}" \
      timeout 3600 "$python" -m torch.distributed.run --standalone --nnodes=1 --node-rank=0 --nproc-per-node=2 \
      "$repo/tools/sm_margin_gate/lane.py" --lane "$lane" --out "$out" > "$out/$lane.log" 2>&1
  echo "$(date -u +%FT%TZ) finished $lane"
done
"$python" - "$out" <<'PY'
import json, pathlib, re, sys
root = pathlib.Path(sys.argv[1]); log = (root / 'margin8.log').read_text()
for rank in (0,1):
    m=json.loads((root/'margin8'/f'rank-{rank:02d}'/'complete.json').read_text())
    expected=m['sm_count']-8
    values=[int(x) for x in re.findall(rf'SM_TARGET_GATE rank={rank} value=(\d+)',log)]
    print('rank',rank,'target expected',expected,'observed counts', {v: values.count(v) for v in set(values)})
    if not values or set(values) != {expected}: raise SystemExit('TE SM target was not consistently observed')
PY
env -u NVTE_EXT_MARGIN_SM CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$python" "$repo/tools/sm_margin_gate/compare.py" "$out" --out "$out/compare.json"
