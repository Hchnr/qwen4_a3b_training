#!/usr/bin/env bash
# Experimental correctness gate. Never modifies or installs into the shared
# environment. The caller must reserve the whole target node first.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

repo=$(cd "$(dirname "$0")/../.." && pwd -P)
base=${QWEN35_BENCH_BASE:-/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe}
python=${BF16_PY:?Set BF16_PY to the pinned shared venv python}
site=${QWEN35_TE_SITE:-$base/runtime-recovery-1741/venv/lib/python3.12/site-packages}
out=${1:?Pass an unused output directory on shared storage}
test ! -e "$out"
mkdir -p "$(dirname "$out")"
mkdir "$out"
exec >"$out/gate.log" 2>&1
finish() { rc=$?; printf '%s\n' "$rc" >"$out/exit"; }
trap finish EXIT

mkdir -p /tmp/qwen35-bf16-PXjBhe
exec 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock
flock -n 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 75

# The exact TE Python sources and binaries are SHA-256 checked before copying;
# extensions are copied, never linked or modified in the original venv.
"$python" "$repo/tools/te_opaque_probe/build_overlay.py" --site "$site" --destination "$out/overlay"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$out/overlay" "$python" "$repo/tools/te_opaque_probe/cpu_gate.py" --overlay "$out/overlay" --backend eager

for lane in baseline overlay; do
  path="$base/causalconv-v170-torch212-sm90/site:$base/flashqla-source:$repo/src:/tmp/qwen4-kickoff-megatron"
  package_root="$site"
  expect=0
  if [[ "$lane" == overlay ]]; then
    path="$out/overlay:$path"
    package_root="$out/overlay"
    expect=1
  fi
  env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
      -u PET_NNODES -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
      CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 PYTHONPATH="$path" \
      timeout --kill-after=15s 900s "$python" -m torch.distributed.run \
      --standalone --nnodes=1 --node-rank=0 --nproc-per-node=2 \
      "$repo/tools/te_opaque_probe/gpu_lane.py" --lane "$lane" \
      --package-root "$package_root" --out "$out"
  # Existing actual-head-count FlashQLA GDN contract checks packed boundaries,
  # rematerialization and all sharded gradients. TE projection modules are
  # compiled before sharding; overlay must capture a TE custom-op node. This
  # is an intra-lane comparison, not a baseline/overlay GDN tensor comparison.
  env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
      -u PET_NNODES -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
      CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 PYTHONPATH="$path" \
      QWEN35_TE_OPAQUE_GDN_GATE=1 QWEN35_EXPECT_TE_OP_CAPTURE="$expect" \
      timeout --kill-after=15s 900s "$python" -m torch.distributed.run \
      --standalone --nnodes=1 --node-rank=0 --nproc-per-node=2 -m pytest -p no:cacheprovider -qs \
      "$repo/tests/contract/test_te_opaque_gdn_gpu.py"
done
CUDA_VISIBLE_DEVICES='' "$python" "$repo/tools/te_opaque_probe/compare_gpu.py" "$out"
