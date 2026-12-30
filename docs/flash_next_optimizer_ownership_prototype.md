# Flash-Next: optimizer ownership prototype

This document describes an experiment, not an implemented GPU optimizer or a measured speedup. The CPU/Gloo mock at `tools/flash_next_optimizer_owner_mock.py` tests the ownership mapping. It is synchronous, allocates full CPU send/receive buffers, uses Python metadata collectives and individual optimizers, and has no FSDP integration, CUDA, checkpointing, or recovery.

`tools/flash_next_optimizer_owner_grouped_proto.py` additionally implements a
device-generic Gloo/CPU or NCCL/CUDA diagnostic path with grouped PyTorch fused
AdamW. The paired 100-iteration test includes differing hyperparameters,
changing `grad=None`, global norm clipping and a synchronized nonfinite skip;
it compares BF16 weights and FP32 master/m/v/step against CPU fused AdamW.
It explicitly checks that a fused AdamW invocation contains multiple tensors.
The Gloo/CPU test has passed. The NCCL/CUDA mode has not been run and the
prototype is not integrated with Megatron FSDP. Gradient clipping/finite checks
are in the test harness, not in the experimental optimizer.

Run only when two suitable GPUs are idle, replacing the device list:

```sh
CUDA_VISIBLE_DEVICES=0,1 FLASH_OWNER_TEST_DEVICE=cuda OMP_NUM_THREADS=1 PYTHONPATH=. \
  python -m unittest discover -s tests/unit -p test_flash_next_optimizer_owner_grouped_proto.py -v
```

The test uses the two visible logical GPUs and reports numerical errors; it
does not measure MFU. Failures after updates or collectives have no recovery
transaction. Do not run the prototype on real training or with a full model.

## Layout and update

Keep the existing model and native FSDP shard layout unchanged. Form an additional optimizer-ownership group over the eight EP ranks within one node. The input to this scheme is each rank's already-reduced, globally checked and clipped FP32 FSDP gradient shard. Each input rank splits each owned parameter shard by element into up to eight pieces. Every optimizer owner stores its piece of each input rank's FP32 master weight, first moment and second moment. Sharding is over different parameters or parameter fragments owned by other EP ranks; these ranks do not hold duplicate expert weights and cannot simply drop or average them.

1. At startup, agree on deterministic origin/parameter/offset metadata and group hyperparameters; send initial BF16 parameter pieces to optimizer owners and construct their FP32 masters. Verify all owners and offsets, including empty pieces.
2. Perform the ordinary WORLD finite-norm check and gradient clipping before the ownership exchange. Identify `grad is None` separately from a zero gradient. Send FP32 gradient pieces from each origin to their owners in bounded, deterministic buckets.
3. Each owner applies the matching AdamW hyperparameters, per-parameter step and weight decay to active pieces; retain FP32 masters and moments. Batch compatible pieces using fused multi-tensor updates while preserving differing step counters and hyperparameters.
4. Send the updated pieces as BF16 back to their original FSDP owners, reconstruct the original parameter layout and wait on the right NCCL/CUDA events before the next forward or reuse of staging buffers. Mark the step committed only after all ranks have completed and validated the exchange.

This preserves the AdamW formula and precision, not necessarily bitwise equality: even CPU fused AdamW produced small rounding differences between whole-tensor and sliced updates. Initial checkpoint state must be mapped to the same owner layout; a real implementation needs checkpoint save/load, per-parameter step restoration, and a layout migration or a versioned topology-specific checkpoint. The mock has neither restart support nor a distributed failure transaction and must never be used for production training.

## Memory and communication accounting

The existing 16-rank 2K GA4 run reports 8.01–8.06 billion local optimizer elements per rank and 89.52–90.06 GiB of CPU FP32 master plus moments per rank. With balanced 8-way ownership, these three arrays require approximately 11.19–11.26 GiB/rank before metadata, padding, optimizer workspace or staging. This is a layout estimate, not an allocation measurement. Peak observed PyTorch allocation was 59.88 GiB/rank in that run, and sampled device use reached up to 80,165 MiB of 81,559 MiB. Reserved memory may be reusable; it is not evidence that the additional state fits. Measure active, reserved and non-PyTorch allocations per phase on all ranks, including initialization and worst-case data, and reserve workspace before testing. The 4K recipe has already OOMed.

At 8.059B elements/rank with all gradients present, each step moves approximately 32.235 GB of FP32 gradients and 16.118 GB of BF16 parameters through the ownership exchange per rank, counting all destinations. Excluding the 1/8 locally retained payload gives approximately 42.3 GB transmitted per rank, plus an equal receive volume, padding, headers and any staging copies. These are payload calculations, not timing or speedup predictions. Cap buffers explicitly; for example, sequential FP32 send/receive buffers of 512 MiB each consume up to 1 GiB, while the BF16 return can reuse them only after the correct stream events. Reusing original FSDP gradient storage requires proving every alias and lifetime against Megatron's flat buffers.

## Minimum two-GPU correctness gate

When two GPUs are available, build an isolated NCCL implementation and start two processes, one GPU each. Use distinct unevenly sized BF16 parameter shards per rank, at least two optimizer groups with different learning rates and weight decay, FP32 clipped gradients, and deterministic initial state. Compare against independent per-origin FP32-master AdamW for at least 100 updates, varying zero, `None`, sparse-use/dense-gradient patterns and parameters smaller than group size. Check all BF16 weights and FP32 masters/moments/step values every update with declared tolerances; track max absolute/relative error, and test small and large values near BF16 rounding boundaries. Compare a synchronized global norm and skip on nonfinite gradients. Include an FSDP-wrapped tiny model, a multi-microbatch accumulation test, allocation/lifetime checks, and repeated stream-order tests.

Test injected failure before collective admission, at each transfer/update stage, and at commit; verify no subsequent forward uses a partial update and that recovery reloads a complete checkpoint. Test save/reload both same topology and any supported remapping. These tests require explicit timeouts and must not leave peers blocked. Only after they pass should the unchanged-data 16-GPU baseline/experiment compare effective tokens/s, measured MFU, peak memory, allocation retries, and loss/gradient behavior without profiler. Node-local interconnect and NCCL environment must be recorded. No result from the CPU mock establishes GPU correctness, fit, or performance.
