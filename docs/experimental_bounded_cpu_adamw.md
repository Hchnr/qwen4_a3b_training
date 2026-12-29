# Experimental bounded CPU AdamW

`qwen_sft.megatron.fsdp_bounded_optimizer.BucketedCPUShardAdamW` is a standalone
candidate and is **not connected to a training recipe**. It preserves the
existing FP32 master/moment/step checkpoint fields and keeps its staging
allocation within `bucket_bytes`. Oversized parameter shards are updated in
slices; each slice uses the same original Adam step and the shard step advances
once. Global finite checks, gradient clipping, skip decisions, synchronized
failure, and process restart remain the caller's responsibility. A failure
following initialization poisons this object: the job must abandon it and
reload a complete checkpoint in a new process.

CPU tests cover multiple groups, zero and absent gradients, multi-step state,
checkpoint reload, oversized shards, and injected failures. For this
particular CPU and input, a 13-element shard split into 3-element slices over
20 random steps produced up to 5 different FP32 second-moment elements relative
to the whole-shard fused implementation (max absolute difference 2.91e-11;
max absolute difference divided by the whole tensor's largest absolute value
1.01e-7). The sampled BF16 weights, FP32 masters, steps and first moments
remained bit-identical. Aligned slice sizes 16, 32 and 1024 with several tested
shard sizes and tails were bit-identical for those samples. These observations
are not an equivalence guarantee or an approved numerical tolerance. An older
snapshot of this candidate passed a single-GPU synthetic, 32 MiB-aligned
large-shard two-step and reload comparison; the current version still requires
GPU regression, native FSDP distributed finite/skip and failure tests, production
DCP tests, and real model capacity and performance measurement.

Run the CPU checks with `python -m pytest -q tests/unit/test_fsdp_bounded_optimizer.py tests/contract/test_fsdp_cpu_optimizer.py`.

A two-GPU synthetic tiny test using real Megatron FSDP v2 compared one direct
optimizer update with the baseline from the same reduced gradients. On rank
0/1, all 682/1,849 nonempty shards matched bitwise for BF16 parameters and
FP32 master, first moment, second moment and step. A 64 KiB bucket split 65/53
shards respectively. Artifacts are under
`/share-mixed/project/eai_pwm/home/hcr/tmp/flash-next-fsdp2-bucket-compare.oioa78_h/`.
This is a single direct update, not a production wrapper, restart, long-term
convergence or MFU test.

A further two-node, 16-GPU tiny frozen-Engram diagnostic used the candidate in
commit `9558b6c` with a 64 KiB staging limit. Baseline, checkpoint-save and
resume phases exited successfully on both nodes. The continuous and resumed
runs matched all 69,288 compared floating tensors bitwise; 2,514/2,514
non-table logical parameters had gradient and master/moment update coverage,
and each rank exercised oversized-shard slicing. The artifacts are under
`/share-mixed/project/eai_pwm/home/hcr/tmp/flash-next-16gpu-bucket-dcp.5oo9mi33/`.
This was a tiny direct-optimizer diagnostic with diagnostic fsdp_dtensor DCP,
not the production training wrapper, the real 180B workload, or an MFU test.
