#!/usr/bin/env bash
# Sequential baseline then rounding64; same node/source/config/input; diagnostics only.
set -euo pipefail
rev=${1:?full commit hash required}
prefix=${2:?unique label prefix required}
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$b/src-$rev"
active_root=''
finish() { rc=$?; trap - EXIT; if [[ -n "$active_root" ]]; then printf '%s\n' "$rc" >"$active_root/supervisor.exit"; fi; exit "$rc"; }
trap finish EXIT
: "${BF16_PY:?shared pinned Python required}"
: "${QWEN35_GATE_GIT_REPO:?isolated git worktree required}"
[[ "$rev" =~ ^[0-9a-f]{40}$ && "$prefix" =~ ^[[:alnum:]][[:alnum:]._-]*$ ]] || exit 2
for mode in off on; do
 label="$prefix-$mode"
 for p in "/tmp/qwen35-bf16-PXjBhe/$label" "$b/$label-longer-audit"; do
  [[ ! -e "$p" && ! -L "$p" ]] || exit 2
 done
done
[[ -z ${QWEN35_PARITY_DIR:-} && -z ${QWEN35_PAIR_ISOLATION:-} && -z ${QWEN35_PAIR_CAPTURE:-} ]] || exit 2
export PYTHONDONTWRITEBYTECODE=1 QWEN35_ALLOC_PERF_DIAG=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset QWEN35_DETERMINISTIC_DIAG QWEN35_CONV_DETERMINISTIC_DIAG QWEN35_CONV_PERF_DIAG CAUSAL_CONV1D_DETERMINISTIC CUBLAS_WORKSPACE_CONFIG NVTE_EXT_MARGIN_SM FLA_TILELANG PYTORCH_CUDA_ALLOC_CONF
export PYTHONPATH="$b/causalconv-v170-torch212-sm90/site:$b/flashqla-source:/tmp/qwen4-kickoff-tilelang.RXWLxo:/tmp/qwen4-kickoff-megatron:$repo/src"
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR=/tmp/qwen35-bench/inductor-cache
export QWEN_SFT_TELEMETRY=1 QWEN_SFT_COMPILE_STATS=1 QWEN_SFT_LOADER_STATS=1
while IFS= read -r name; do case "$name" in PET_*|TORCHELASTIC_*) unset "$name";; esac; done < <(compgen -e)
conv="$b/causalconv-v170-torch212-sm90/site/causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so"
printf '%s  %s\n' 1b357eac8a9f5925bfda09f60d8c8d334281740be548030ffe3de71320752410 "$conv" | sha256sum --check --status
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$rev"
"$BF16_PY" - "$conv" <<'PYCODE'
import pathlib, sys, torch, causal_conv1d_cuda
assert pathlib.Path(causal_conv1d_cuda.__file__).resolve() == pathlib.Path(sys.argv[1]).resolve()
assert not torch.are_deterministic_algorithms_enabled() and not torch.cuda.is_initialized()
print('Preflight: extension', causal_conv1d_cuda.__file__, 'torch global deterministic=false', flush=True)
PYCODE
mkdir -p /tmp/qwen35-bf16-PXjBhe
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9 || { echo 'benchmark lock held' >&2; exit 75; }
cd "$repo"
ulimit -n 65536
for mode in off on; do
 label="$prefix-$mode"
 root="/tmp/qwen35-bf16-PXjBhe/$label"
 if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then echo 'GPU occupied' >&2; exit 75; fi
 [[ ! -e "$root" && ! -L "$root" ]] || exit 2
 mkdir "$root"
 active_root="$root"
 if [[ "$mode" == on ]]; then export PYTORCH_ALLOC_CONF=expandable_segments:True,roundup_power2_divisions:64; else export PYTORCH_ALLOC_CONF=expandable_segments:True; fi
 printf 'Starting %s at %s source=%s allocator=%s\n' "$label" "$(date -uIs)" "$rev" "$PYTORCH_ALLOC_CONF"
 port=$("$BF16_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
 pids=()
 for ((i=0; i<8; i++)); do
  env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u LOCAL_WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
      -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
      RANK="$i" LOCAL_RANK="$i" LOCAL_WORLD_SIZE=8 WORLD_SIZE=8 NODE_RANK=0 GROUP_RANK=0 ROLE_WORLD_SIZE=8 \
      MASTER_ADDR=127.0.0.1 MASTER_PORT="$port" "$BF16_PY" -u -m qwen_sft.train \
      --config configs/run/qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_validate24.toml \
      --init "$b/init-recovered" --out "$root/run" --no-checkpoint >>"$root/train.log" 2>&1 &
  pids+=("$!")
 done
 remaining=8
 while (( remaining > 0 )); do
  if wait -n; then remaining=$((remaining-1)); else
   for pid in "${pids[@]}"; do
    parent=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d '[:space:]') || true
    [[ "$parent" != "$$" ]] || kill "$pid" 2>/dev/null || true
   done
   wait || true
   printf '1\n' >"$root/exit"
   echo "Training failed: $label" >&2; exit 1
  fi
 done
 printf '0\n' >"$root/exit"
 "$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$rev"
 "$BF16_PY" "$repo/tools/audit_training_run.py" --run "$root/run" --out "$root/integrity.json"
 "$BF16_PY" - "$root/run/run_config.json" "$root/integrity.json" "$mode" <<'PY'
import json,sys
cfg=json.load(open(sys.argv[1])); audit=json.load(open(sys.argv[2])); mode=sys.argv[3]
assert audit['status']=='PASS'
assert cfg['allocator_comparison_env']==('expandable_segments:True,roundup_power2_divisions:64' if mode=='on' else 'expandable_segments:True')
PY
 "$BF16_PY" "$repo/tools/compare_performance.py" --run "$label" "$root/run" "$root/train.log" \
  --warmup-steps 4 --peak-bf16-tflops 989.4 --out "$root/performance.json"
 QWEN35_AUDIT_BASE="$b" QWEN35_AUDIT_NODES=/tmp/qwen35-bf16-PXjBhe "$BF16_PY" "$repo/tools/audit_fixed_longer.py" "$label"
 printf '0\n' >"$root/supervisor.exit"
 active_root=''
 printf 'Completed and audited %s at %s\n' "$label" "$(date -uIs)"
done
"$BF16_PY" "$repo/tools/allocator_retry/compare_pair.py" "$b/$prefix-off-longer-audit/replay-audit.json" "$b/$prefix-on-longer-audit/replay-audit.json"
