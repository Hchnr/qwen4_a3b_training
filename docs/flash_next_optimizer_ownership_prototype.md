# Flash-Next: optimizer ownership prototype

## CORRECTION: ownership does not divide total optimizer state by eight

The 11.19–11.26 GiB/rank estimate in the previous version was wrong and must not be used.
Each optimizer owner receives one eighth of **each of eight distinct origin
shards**, so it holds about one whole original rank's worth of optimizer state,
not one eighth. Repartitioning without eliminating proven replicas preserves
total state. This proposal does **not** make a fully GPU-resident FP32 AdamW fit.

The actual a02 16-rank initialization events total 128,799,735,664 FP32 master
values. The audited BF16 checkpoint contains 179,999,981,424 values, of which
the frozen Engram table contains 51,200,245,760: the remaining number is exactly
128,799,735,664. Equal totals are consistent with one global copy and leave no
net surplus, but do **not** prove individual global-coordinate coverage: an
explicit name/placement/offset audit is still needed to exclude canceling
overlap and omission. In particular, assuming an additional EDP2 factor would
require proving duplicated optimizer coordinates, not just identical shapes.

The measured master plus two moment arrays total 720.43/719.02 GiB across
nodes 0/1, or 90.05/89.88 GiB per GPU after ideal *node-local* balancing; the
measured capacities are 637.18 GiB/node. Across all 16 GPUs those arrays total
1,439.45 GiB, versus 1,274.36 GiB of physical HBM, before model weights,
gradients, communication, activations or allocator overhead. Thus even a
perfectly balanced WORLD16 redistribution of these states cannot fit without
proven deduplication or changing storage/precision semantics.

A bounded ownership exchange prototype was explored on CPU/Gloo, but is not
being pursued as an all-GPU path: bounding staging does not change persistent
state size. The existing CPU/Gloo grouped prototype remains a mathematical
ownership test, not a recommendation to deploy ownership. No full-model FSDP
or GPU test has run.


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

The existing 16-rank 2K GA4 run reports 8.01–8.06 billion local optimizer elements per rank and 89.52–90.06 GiB of CPU FP32 master plus moments per rank. Balanced ownership moves, but does not divide, these distinct origin shards: see the correction above. Peak observed PyTorch allocation was 59.88 GiB/rank in that run, and sampled device use reached up to 80,165 MiB of 81,559 MiB. Reserved memory may be reusable; it is not evidence that additional state fits. Any hybrid streaming design must measure active, reserved and non-PyTorch allocations per phase on all ranks and bound staging and workspace. The 4K recipe has already OOMed.

The amounts below describe redistribution payload, not a workable all-GPU
state budget. At 8.059B elements/rank with all gradients present, each step moves approximately 32.235 GB of FP32 gradients and 16.118 GB of BF16 parameters through the ownership exchange per rank, counting all destinations. Excluding the 1/8 locally retained payload gives approximately 42.3 GB transmitted per rank, plus an equal receive volume, padding, headers and any staging copies. These are payload calculations, not timing or speedup predictions. Cap buffers explicitly; for example, sequential FP32 send/receive buffers of 512 MiB each consume up to 1 GiB, while the BF16 return can reuse them only after the correct stream events. Reusing original FSDP gradient storage requires proving every alias and lifetime against Megatron's flat buffers.

## Minimum two-GPU correctness gate

When two GPUs are available, build an isolated NCCL implementation and start two processes, one GPU each. Use distinct unevenly sized BF16 parameter shards per rank, at least two optimizer groups with different learning rates and weight decay, FP32 clipped gradients, and deterministic initial state. Compare against independent per-origin FP32-master AdamW for at least 100 updates, varying zero, `None`, sparse-use/dense-gradient patterns and parameters smaller than group size. Check all BF16 weights and FP32 masters/moments/step values every update with declared tolerances; track max absolute/relative error, and test small and large values near BF16 rounding boundaries. Compare a synchronized global norm and skip on nonfinite gradients. Include an FSDP-wrapped tiny model, a multi-microbatch accumulation test, allocation/lifetime checks, and repeated stream-order tests.

Test injected failure before collective admission, at each transfer/update stage, and at commit; verify no subsequent forward uses a partial update and that recovery reloads a complete checkpoint. Test save/reload both same topology and any supported remapping. These tests require explicit timeouts and must not leave peers blocked. Only after they pass should the unchanged-data 16-GPU baseline/experiment compare effective tokens/s, measured MFU, peak memory, allocation retries, and loss/gradient behavior without profiler. Node-local interconnect and NCCL environment must be recorded. No result from the CPU mock establishes GPU correctness, fit, or performance.

## Alternative: direct GPU updates with CPU-stored state

`tools/flash_next_gpu_streamed_adamw_proto.py` is a synchronous single-tensor
experiment: FP32 master and moments stay in CPU memory and are copied in
bounded chunks to the same GPU as the BF16 model shard and FP32 gradient. Fused
AdamW updates the GPU chunks, then the three FP32 state arrays are copied back.
It does not implement NCCL, Megatron/FSDP, overlapping streams, grouped
parameters, multi-rank nonfinite handling, asynchronous commit, or recovery;
it must not be used for training. A mid-update exception poisons the instance.

For 8.059B local elements and all gradients active, it moves approximately
96.71 GB in **each direction** per step for FP32 master/m/v, excluding overhead.
The existing CPU optimizer transfers FP32 gradients to CPU and updated model
weights back; the two schemes have different traffic and overlap properties.
This byte calculation alone does not establish throughput or an improvement.
Pinned CPU state may also worsen host-memory pressure. Phase-specific device
memory, pageable/pinned placement, CPU NUMA and actual PCIe bandwidth need
measurement before a full-model attempt.

The CPU reference test performs 100 iterations including 15 `None`-gradient
skips, and compares BF16 values and FP32 master/m/v/step against whole-tensor
CPU fused AdamW. On the recorded CPU run max absolute master/moment/BF16 errors
were 1.19e-7 / 9.31e-9 / 0. The CUDA test is **not yet run**; it uses the same
reference and predeclared tolerances. When a GPU is idle and reserved:

```sh
FLASH_STREAMED_ADAM_DEVICE=cuda OMP_NUM_THREADS=1 PYTHONPATH=src:. \
  python -m unittest discover -s tests/unit -p test_flash_next_gpu_streamed_adamw_proto.py -v
```

After that passes, a separate one-GPU transfer microbenchmark may compare two
synchronous implementations on the same synthetic tensor. It does not measure
model MFU or prove a full training speedup. Reserve resources and select an
appropriately bounded allocation before using `--confirm-reserved-gpu`:

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. python tools/flash_next_gpu_streamed_adamw_bench.py \
  --confirm-reserved-gpu --elements 16777216 --chunk 4194304 --threads 8 --steps 10
```

Both variants report per-step samples and declared payload sizes, plus actual
numerical differences. If its numerical comparison fails, the script reports
errors and exits nonzero; performance results from that run are not accepted.
A tiny/synthetic pass is insufficient to establish real-FSDP correctness,
memory fit, host pressure, or end-to-end throughput.
