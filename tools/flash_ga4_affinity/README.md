# GA4 OMP8 rank-local CPU affinity diagnostic

Default is disabled. Only the existing 60-step, 2K, GA4, WORLD16 no-save
local diagnostic with OMP8 can enable it, with
`QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY=rank12`. The flag is captured in the run
snapshot and checked before every optimizer update. The single-variable A/B
keeps OMP8, the model, data, BF16, Top-10, and training settings unchanged.

After Megatron's GPU-NUMA binding, an additional pre-wrap hook inspects each
rank's *actual CUDA device PCI address*, device NUMA node, allowed CPUs, and
physical-core / SMT topology. WORLD validates two distinct 8-rank hosts, eight
unique GPUs per host, four GPUs per NUMA node, and 48 physical cores with both
SMT siblings per node. Each rank receives 12 whole cores (24 logical CPUs),
non-overlapping with other local ranks. Existing thread masks are intersected,
never widened. If any current thread has no allowed CPU in its assigned mask,
all ranks reject before changing masks. Failure while binding or recording is
also propagated to all ranks, which must terminate; it is not a recovery path.
Output `cpu_affinity/rank_NNNNN.json` records the actual mask and device.

Prepare a unique staged source directory from the pinned OMP8 baseline:

```
python tools/flash_ga4_affinity/prepare_bundle.py \
  --baseline /tmp/flash-ga4-omp8-a02/run --repo "$PWD" \
  --output /tmp/flash-ga4-affinity-unique
```

The data admission, two-node environment/source proof, fresh resource checks,
node-local deployment, run-specific authenticated barrier, and GPU correctness
checks remain required before launch. The helper is not a training launcher.
Run the existing controlled comparison only after the current training exits;
check thread and NUMA placement, no skipped/NaN steps, allocator/cgroup peaks,
and input identity, and derive effective tokens/s and MFU from the identical
coordinated interval. CPU-only tests and the topology plan do not establish
WORLD16 GPU correctness, performance, or speedup. More CPU contention or slower
NCCL/helper threads can make partitioning worse; use a fresh process to undo it.
