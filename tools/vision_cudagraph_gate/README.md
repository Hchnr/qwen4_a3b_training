# Three-layer CUDA Graph boundary gate

This is an experimental check, not evidence that the graph boundary clone fixes
training. Do not run alongside a training job. The three-layer gate runs one
GPU, with original BF16 checkpoint weights, native packed THD frame boundaries,
GA4, three separate updates, and a non-captured reference. It checks outputs,
input and accumulated parameter gradients, frame isolation, updates and actual
CUDA Graph replays in each slot of the last update. The process exits nonzero
if any of these checks fails.

On an otherwise idle H100 node with the recovered shared environment and local
Megatron checkout:

```bash
base=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$base/vision-graph-clone-work"
cd "$repo"
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
    -u MASTER_ADDR -u MASTER_PORT -u GROUP_RANK -u ROLE_RANK \
    -u ROLE_WORLD_SIZE -u PET_NNODES -u NODE_RANK \
    CUDA_VISIBLE_DEVICES=0 QWEN35_BENCH_BASE="$base" \
    PYTHONPATH="$repo/src:/tmp/qwen4-kickoff-megatron" \
    "$base/runtime-recovery-1741/venv/bin/python" \
    tools/vision_cudagraph_gate/gate_multi.py \
    --config "$repo/configs/run/qwen35_bf16_16128_g32_balance_fixed_vision_cudagraph_clone.toml" \
    --checkpoint "$base/init-recovered/iter_0000000" \
    --clone-outputs --updates 3
```

The trace and checkpoint live in `QWEN35_BENCH_BASE`; `repo` may point to a
different checkout of this commit. Add `--preflight` to verify checkpoint
weights, input grids, and argument plumbing without initializing GPU or
running the graph. CUDA Graphs, compilation, optimizer and entire-model memory
are not validated by preflight. The older three-layer gate without the clone
failed on its second GA4 microbatch during backward. Runtime and peak memory of
the clone variant have not been measured.
