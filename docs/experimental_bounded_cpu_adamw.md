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
