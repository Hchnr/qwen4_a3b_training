# Static expert placement: EP4 diagnostic result

2026-12-30: a worker-local synthetic 48-layer Flash-Next proxy ran separately as
baseline and static placement on H100 GPU0–3, BF16, EP4/EDP1, real Megatron
FSDP v2 and Transformer Engine grouped experts, 16 experts/Top10, GA2, random
synthetic image/text and QSA's dense masked fallback. It enabled trunk, MTP and
vision recomputation; router hooks recorded 2–4 calls/layer in both runs. Fresh
random weights were matched by semantic expert ID; a synthetic replay marker
was used solely to exercise the placement installer. This does not validate
actual HF import/proof, Action58, two-node EP8/EDP2, optimizer restoration,
checkpoint/resume, full-model memory, or throughput/MFU.

Both torchruns and the independent comparator exited 0. Global grad norm before
clipping was 1.5502653 baseline and 1.5501220 placed; both exceeded the test
threshold 0.0001, so clipping was exercised. All optimizer-owned expert and
other state keys were matched after mapping physical expert slots back to their
semantic IDs. Across 1,568 expert tensors / 19,267,584 elements, expert gradient
relative L2 difference was 0.0058672; across 1,067 other shard tensors /
11,185,888 elements it was 0.0059087. The maximum absolute FP32 AdamW master
update differences were 7.90e-6 expert and 7.67e-4 other. The aggregate gradient
limit was 0.05 and master max difference limit 0.0021. This reports group
aggregates, not a per-tensor strict numerical equivalence proof.

Placement took ~2.495 s on each rank for the *tiny* 49-layer model. Peak PyTorch
allocated was ~542 MiB; while the program was running, NVML reported around
11.8 GiB/card including context and other non-allocator allocations. All four
test GPUs were 0 MiB after the run. These measurements do not predict 180B
memory or migration time.

Worker-local evidence directory: `/tmp/flash-expert-mfsdp4.3g9ixpIq`. It
contains `baseline.log`, `placed.log`, three exit files, `out/comparison.json`,
all eight per-rank `.pt` state/gradient test artifacts, and `outputs.sha256`.
Do not treat those `.pt` files as resumable checkpoints. Output manifest SHA256:
`12f101eba64e803b24ce844287ce05bd103096cf8c5a030d7d819135c2afb3b7`.
Source manifest SHA256:
`1278185f01051d93d06bb8f5cbd08f6ef3597c75ccb2220b488cf403b601846a`.
Layout SHA256:
`4b0f96eea0be9efcaba65cf10366f5d2746d84f4dde8ac450d7543fd8301797c`.
Probe SHA256:
`5804cc430452f4e90f9a0d1097a062352ad33671a376c3c3942e4631161e6b6e`.
Comparator SHA256:
`b467412315604141f28e7494d565d995e2169527abcd6df737552029489d1168`.
The pinned Megatron tree is `/tmp/qwen4-kickoff-megatron` on this worker.

A complete single-node command, after independently checking/locking physical
GPU0–3 and staging the isolated source and layout into a new `test_dir`, is:

```bash
set -euo pipefail
test_dir=/tmp/flash-expert-mfsdp4.3g9ixpIq
exec 9>/tmp/qwen-flash-next-gpu01.lock
exec 8>/tmp/qwen-flash-next-gpu23.lock
flock -n 9 && flock -n 8
for gpu in 0 1 2 3; do
  state=$(nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  awk -F, '$1+0==0 && $2+0==0 {ok=1} END {exit !ok}' <<< "$state"
  apps=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  test -z "$apps"
done
export CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export FLASH_TINY_RUN="$test_dir/out" PYTHONPATH="$test_dir/src:/tmp/qwen4-kickoff-megatron"
export FLASH_PLACEMENT_SHA=4b0f96eea0be9efcaba65cf10366f5d2746d84f4dde8ac450d7543fd8301797c
export FLASH_PLACEMENT_FILE="$test_dir/layout.json"
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset QWEN_FLASH_MFU_WINDOW QWEN_FLASH_MFU_SESSION QWEN_FLASH_MFU_INTERVAL || true
for key in ${!PET_@} ${!TORCHELASTIC_@}; do unset "$key"; done
ulimit -c 0
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
for mode in baseline placed; do
  export FLASH_PLACEMENT_MODE="$mode"
  timeout --kill-after=15s 900s "$python" -m torch.distributed.run --standalone --nproc-per-node=4 --max-restarts=0 "$test_dir/flash_next_placement_mfsdp_probe.py" > "$test_dir/$mode.log" 2>&1
  printf '%s\n' "$?" > "$test_dir/$mode.exit"
done
"$python" "$test_dir/compare_flash_next_placement_mfsdp.py" "$test_dir/out" "$test_dir/layout.json" > "$test_dir/compare.log" 2>&1
printf '%s\n' "$?" > "$test_dir/compare.exit"
nvidia-smi --id=0,1,2,3 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits > "$test_dir/gpu-after.txt"
```

The command's target path is the already completed evidence directory, so use a
new unique directory for any repeat; stage the scripts, `layout.json` and full
`src/qwen_sft` snapshot there, verify SHA, and create a new empty `out` directory.
The displayed command exits immediately on a failed run; the original launcher
also explicitly recorded nonzero exit status and did not proceed to the next
mode on failure. Do not run concurrently with other work on those GPUs.
