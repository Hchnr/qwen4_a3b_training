# Finalize cache-release diagnostic

This is an explicitly invoked, default-off diagnostic launcher. Production
training does not import it. Both `observe` and `release` synchronize the GPU
and capture the same CUDA allocator counters and matching-device NVML bytes at
the same boundary. `release` additionally calls `torch.cuda.empty_cache()`.
It releases only unused releasable allocator segments; active tensors and split
segments are not freed. There is no claim of a lower earlier peak or a fix for
NCCL OOM. Extra synchronization, telemetry, file I/O and cache refills perturb
timing and may worsen peak usage or throughput. Host times include action and
post-sync and are not GPU-kernel times; compare identical observe/release runs.

**This is not the b759 boundary.** This launcher acts before the complete
`finalize_model_grads` call, before that function invokes FSDP
`finish_grad_sync`. b759 injected its action inside the pinned finalizer, after
gradient synchronization and immediately before the token all-reduce. Its
measured CUDA free increase (median 8.951 to 20.392 GiB) applies only to b759's
later boundary and workload; it cannot be attributed to this earlier launcher.
Changing the boundary and enabling cache release simultaneously would confound
comparison. Any earlier-boundary result requires its own observe/release A/B.

The launcher binds its own hash and pinned Megatron training and schedule
hashes, requires fresh local no-save diagnostics, one model, MBS1, non-pipeline
schedule, no combined overlap schedule and a matching finalize hook. WORLD16
requires sequence 4096; WORLD2 is for tiny diagnostics. The wrapper counts
successfully returned backward calls and refuses release unless all scheduled
microbatches have completed and finalize is called exactly once. An absent or
invalid allocator/NVML measurement, unknown UUID mapping, altered source,
unsupported schedule, missing expected callback or missing record fails the
test. Original gradients, collectives and optimizer ordering are unchanged by
the wrapper, but synchronization changes stream timing; a mock does not prove
the full implementation safe. Log files are exclusively created per rank.

This tool is not bound by the current production launcher, so **do not run it
on 16 GPUs** before a fresh cross-node admission binds its source, mode, config,
runtime, process group, output and all ranks. Never bypass resource locks,
import proof, the independent real-data gate, or checkpoint restrictions.

## Predeclared tiny GPU contract

After current work has released the devices, run a fresh, locked WORLD2 tiny
Megatron FSDP-v2 workload with identical deterministic initialization and
inputs, BF16, no FP8, MBS1 and GA2, at least three optimizer updates. Repeat
observe twice (A/A), then release once, with the same code, allocations,
logging, synchronization, thread counts and paired seeds. Record all ranks'
unscaled and normalized grads, loss/auxiliary terms, updated parameters, Adam
master/m/v and optimizer counters immediately after each update. Require
bitwise equality for all losses and tensors in both A/A and A/B; any mismatch,
non-finite or missing record is failure, not a tolerance adjustment. Require
all rank process exits zero, no leaked device processes, one cache record per
rank per update, expected GA count and correct CUDA/NVML UUID binding. If A/A
is not bitwise repeatable, results are inconclusive and need a separately
specified statistical contract before any performance experiment.

For each rank report before/after allocated, active, reserved, inactive split,
retries/OOMs, NVML used/free and synchronized action/observer duration. A lower
NVML allocation at the boundary is an observation only; compare CUDA lifetime
and per-phase peaks separately. A positive release in a tiny case does not
prove a 4K reduction. Include a negative case with only active allocations,
which must remain unchanged. Check no failed/incomplete records and preserve
full logs; handle any process failure through the existing diagnostic guard.

Before any 4K GA2 job, use the separately built 60-update data gate and fresh
import/source proofs. Predeclare the memory margin: as a conservative initial
diagnostic criterion, after the first and subsequent update, every rank must
have >=2 GiB NVML free on a freshly sampled idle-in-phase reading, without an
allocator OOM; below this is insufficient headroom and no long run is accepted.
This is an engineering threshold, not a guarantee against transient peaks. Do
not change both GA and cache mode in one A/B, or infer MFU from these numbers.
