# Experimental CUDA Graph partition-output isolation gate

The opt-in implementation is **unverified on CUDA**. It leaves CUDA Graph
Trees' native lifetime checks enabled and isolates fresh boxed partition
outputs outside captured kernels. An output passes through only when it is
exactly one original input object, with unchanged metadata and version; the
input snapshot holds only weak references. Reconstructed views, multiple
aliases, mutated inputs and unproven identities still fail closed.
Even if this gate passes, test the full FSDP2 recipe and peak memory separately.

The gate compares original BF16 checkpoint weights in three native vision
layers, two real THD frame layouts, four backward microbatches per update and
three updates. It checks outputs, input gradients, accumulated parameter
gradients, frame isolation, parameter updates and actual graph replay.

When a node is idle and exclusively reserved, with its native Megatron checkout:

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-vision-partition-copy-1229
cd "$repo"
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
    -u MASTER_ADDR -u MASTER_PORT -u GROUP_RANK -u ROLE_RANK \
    -u ROLE_WORLD_SIZE -u PET_NNODES -u NODE_RANK \
    CUDA_VISIBLE_DEVICES=0 QWEN35_BENCH_BASE="$b" \
    PYTHONPATH="$repo/src:/tmp/qwen4-kickoff-megatron" \
    "$b/runtime-recovery-1741/venv/bin/python" \
    tools/vision_graph_partition_gate/gate_multi.py \
    --config "$repo/configs/run/qwen35_bf16_16128_g32_balance_fixed_vision_cudagraph_partition_copy.toml" \
    --checkpoint "$b/init-recovered/iter_0000000" --partition-copy --updates 3
```

An unsupported alias, input mutation, unsupported output or graph-overwrite
exception is a failed gate, not permission to bypass a check. The copied-byte
and isolation-call counts are logged by the compiler context. Measure the
resulting memory and end-to-end performance only after all numerical checks pass.
