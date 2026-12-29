# Static expert placement: single-node EP8 diagnostic result

2026-12-30: worker GPU0–7 ran a synthetic 48-layer Flash-Next proxy as fresh
baseline and placed jobs: BF16, **EP8/EDP1 on one node**, 16 experts and real
Top10, Megatron FSDP v2, Transformer Engine grouped experts, GA2, randomized
synthetic image/text, and QSA dense masked fallback at S=96. Trunk, MTP and
vision recomputation were enabled. Both jobs, all 8 ranks and the independent
semantic-expert comparator exited 0; all eight GPUs subsequently reported
0 MiB and no compute app, and the test processes exited.

The global pre-clip norm was 1.133724093 baseline vs 1.133723974 placed; the
0.0001 clipping threshold was exceeded in both jobs. All 16 per-rank losses
were equal at their recorded float precision. Across 1,568 expert gradient
shards / 19,267,584 elements, aggregate gradient relative L2 difference was
0; across 1,275 other shards / 11,185,888 elements it was 9.25e-8. Maximum
absolute FP32 AdamW master-state differences were 7.45e-9 for expert and
1.89e-7 for other parameters. The comparator also checks all state inventories,
optimizer step numbers and router hook counts; every layer's router ran 2–4
times in both jobs. Gradient tolerance was relative L2 0.05, and master max
absolute difference tolerance 0.0021. These are aggregate numerical results,
not bitwise equality of every tensor.

The 49-layer **tiny** permutation took 10.563–10.567 s across ranks; this is not
180B migration latency. Maximum PyTorch allocated/reserved was 519.3/730 MiB
baseline and 519.3/682 MiB placed. NVML during the run showed around 14.9 GiB
per GPU, including context and non-PyTorch allocations. Baseline ran from
19:33:13–19:35:46 UTC, placed from 19:35:46–19:38:09 UTC.

Limitations: synthetic random weights and samples; a test-only synthetic replay
marker, not an HF weight proof; EP8/EDP1 rather than two-node EDP2; no real 180B
training, no checkpoint/resume or convergence validation, no latency/MFU
measurement. The saved per-rank `.pt` files are comparison artifacts, not model
checkpoints.

Original worker directory: `/tmp/flash-expert-ep8.PvyPxJPC/`, including logs,
exit files, 16 rank artifacts, `out/comparison.json` and `outputs.sha256`.
SHA256:

- Source manifest of the copied v2 bundle: `4893b2ece4b029f7211ae07793cff36d91d49592c7d2646d61f999bdeedca229`
- Expert migration module: `a117c4e59ec61d93e53a0fcf254facd9ee561105c0bf145e223e6fd081737b58`
- Diagnostic installer module: `3f46ac28505ec9a18b8c571c76115a45fc2cf75bb302cbcf561bb5f02085e031`
- Layout: `92e293b62bcbe85f929d8e249d13284f60f0478633ae3de4c8bde060bf191e36`
- EP8 probe: `870472c217f8a6e068767081be8667c11003d4f65bf5aafdbc148ad8267716f8`
- EP8 comparator: `de496538612fc174c9822342a24d44c3f5c5970bdc2bb18792d46860bf670c5b`
- Comparison JSON: `06c9d13d31c3eb626114491c32eb5a9e6556ef9aaf44f80c8c9ee6126fb4c6f8`
- Rank artifact hash manifest: `62ec960637fa2121e64b9c14549836af28e290d2ba83cf2d9d853ef3b6613d7a`

After staging a fresh source snapshot, probe, comparator and identical layout
in a **new** local `test_dir`, the following is the complete worker command
used for resource admission, the two sequential phases and comparison:

```bash
set -euo pipefail
test_dir=/tmp/flash-expert-ep8.PvyPxJPC  # use a new unique directory to repeat
exec 9>/tmp/qwen-flash-next-gpu01.lock
exec 8>/tmp/qwen-flash-next-gpu23.lock
exec 7>/tmp/qwen-flash-next-gpu45.lock
exec 6>/tmp/qwen-flash-next-gpu67.lock
flock -n 9 && flock -n 8 && flock -n 7 && flock -n 6 || exit 75
for gpu in {0..7}; do
  state=$(nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  awk -F, '$1+0==0 && $2+0==0 {ok=1} END {exit !ok}' <<< "$state" || exit 3
  apps=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  test -z "$apps" || exit 3
done
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv > "$test_dir/gpu-before.csv"
cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max > "$test_dir/cgroup-before.txt"
cat /proc/pressure/memory > "$test_dir/psi-before.txt"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export FLASH_TINY_RUN="$test_dir/out" PYTHONPATH="$test_dir/src:/tmp/qwen4-kickoff-megatron"
export FLASH_PLACEMENT_SHA=92e293b62bcbe85f929d8e249d13284f60f0478633ae3de4c8bde060bf191e36
export FLASH_PLACEMENT_FILE="$test_dir/layout.json"
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset QWEN_FLASH_MFU_WINDOW QWEN_FLASH_MFU_SESSION QWEN_FLASH_MFU_INTERVAL || true
for key in ${!PET_@} ${!TORCHELASTIC_@}; do unset "$key"; done
ulimit -c 0
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
rc=0
for mode in baseline placed; do
  export FLASH_PLACEMENT_MODE="$mode"
  date -u +'%FT%TZ' > "$test_dir/$mode.start"
  set +e
  timeout --kill-after=15s 900s "$python" -m torch.distributed.run --standalone --nproc-per-node=8 --max-restarts=0 "$test_dir/flash_next_placement_ep8_probe.py" > "$test_dir/$mode.log" 2>&1
  rc=$?
  set -e
  printf '%s\n' "$rc" > "$test_dir/$mode.exit"
  date -u +'%FT%TZ' > "$test_dir/$mode.end"
  [ "$rc" -eq 0 ] || break
done
if [ "$rc" -eq 0 ]; then
  set +e
  "$python" "$test_dir/compare_flash_next_placement_ep8.py" "$test_dir/out" "$test_dir/layout.json" > "$test_dir/compare.log" 2>&1
  rc=$?
  set -e
  printf '%s\n' "$rc" > "$test_dir/compare.exit"
fi
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv > "$test_dir/gpu-after.csv" 2>&1 || true
cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max > "$test_dir/cgroup-after.txt" || true
exit "$rc"
```

The path shown above is the completed original; do not rerun there. Independently
verify GPU ownership, check source/layout hashes and create the new `out`
directory before running. Never start concurrently with another training job
on the same worker GPUs.
