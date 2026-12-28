# Qwen3.5 vision stack FSDP2 numeric gate

This is an opt-in two-rank NCCL GPU test, not a benchmark. It compares native
per-layer and one-unit vision FSDP2 wrapping, with vision parameters and
reductions retained across four microbatches. Inputs are complete original
images from a real recorded Action58 pack; the pack is reloaded and its token,
mask, image and metadata hashes are checked by the existing compact-padding
gate. Both lanes have the actual Qwen3.5 TE vision implementation, full
hidden size and real checkpoint weights for each of the first three decoder
layers; other vision parameters are identically seeded. The visual stage uses
native patch embedding, rotary layout, checkpointed decoder and patch merger.
Before FSDP wraps either lane, it resets Megatron's model-parallel CUDA RNG
tracker and checks every parameter and buffer against the reference lane
byte-for-byte. Each lane also checks the complete initial-state fingerprint
across the two data-parallel ranks. Initial-state mismatches are failures, not
silently repaired or accepted as FSDP differences. Both the original and the
compact recorded packing layouts are independently reconstructed and verified.

Each rank compares both image outputs and pixel input gradients for every
microbatch, all local vision parameter gradients before two optimizer steps,
and all local parameter values after each step. It checks unsharded residency
for the first three microbatches and reshards at the fourth. All tensors must be
finite and have relative L2 error <= 0.015 plus a small absolute floor. This
comparison tolerates BF16 reduction-order differences; it is not bitwise
parity, does not validate language-model gradients, long-run convergence or
all 27 decoder layers. The optimizer here is torch AdamW on GPU rather than
the production exact-low-bits optimizer. The test must not be used as MFU data.

CPU-only helper checks, without GPU or Megatron imports:

    CUDA_VISIBLE_DEVICES='' $BF16_PY tests/contract/test_vision_stack_real_gate_cpu.py

For GPU execution first confirm both GPUs and the node are idle and acquire
the same benchmark lock as training; do not delete the lock file. Example, on
a node with the restored pinned Megatron checkout at /tmp/qwen4-kickoff-megatron:

    b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
    w=$b/work-visionstack-real-gate
    export BF16_PY=$b/runtime-recovery-1741/venv/bin/python
    cd "$w"
    mkdir -p /tmp/qwen35-bf16-PXjBhe/vision-stack-real-gate
    (
      flock -n 9 || exit 75
      test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 75
      env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
        -u PET_NNODES -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
        CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 \
        PYTHONPATH=/tmp/qwen4-kickoff-megatron:$w/src \
        "$BF16_PY" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
        tools/vision_stack_real_gate/gate.py \
        --config "$b/src-64494f6/configs/run/qwen35_bf16_16128_g32_flashqla_core21_compact_language_rope_visionstack_validate24.toml" \
        --checkpoint "$b/init-recovered/iter_0000000" \
        --trace "$b/results/master-16128-flashqla-core21-compact-lrope-visionstack-recovery1741/trace/dp_rank_00000.jsonl" \
        --contract-file "$w/tests/contract/test_qwen35_compact_padding_gpu.py" \
        --scratch /tmp/qwen35-bf16-PXjBhe/vision-stack-real-gate
    ) 9>/tmp/qwen35-bf16-PXjBhe/benchmark.lock

The original gate failed its first forward-output comparison by relative L2
about 1.388; it reset the torch RNG but not Megatron's separate RNG tracker.
The corrected gate has not yet been run on GPU. This tracker issue is a likely
cause, not proof that the FSDP implementations are equivalent. Runtime and
peak memory are unknown. Keep the stated tolerance and use unique log files.
