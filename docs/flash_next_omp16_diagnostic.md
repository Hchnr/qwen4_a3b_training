# Flash-Next GA4 OMP16 diagnostic preparation

This is preparation for a single-variable **2K / GBS64 / GA4 / OMP8 vs OMP16**
measurement, not a measured result or authorization to start a job. Keep BF16,
EP8/EDP2, the same fixed Action58 data, QSA/MTP objectives, 60-step diagnostic,
GPU models, runtime, monitor, checkpoint, optimizer, and all other settings
unchanged. Both arms should run the **same new source bundle**, with only the
process-wide requested OMP count changed. Do not infer MFU from CPU timings.

The pinned OMP8 source rejected 16 twice: Python's strict whitelist and the
`train_node.sh` shell whitelist. This branch extends both to `2,8,16`, and does
not change their behavior for 2/8. `prepare_bundle16.py` starts from the exact
278-entry OMP8 manifest `a4e958a29bf41a7e89fefd989fe75d7ffcc911ea62b21c469288be334bebd8f7`,
checks each baseline and replacement hash, and replaces only those two files.
A fresh local bundle from the original OMP8 snapshot has manifest SHA256
`7f9ca118209fdfd7e43f74d627e764e0f62c9ffad36e29c50d59d49cb3d93dbe`;
`sha256sum -c` and the 16-rank fixed-data/denominator source gate passed.
The gate is not a gradient-equivalence or production-training test.

CPU tests on the controller: 5 unit tests passed, including fresh-process
actual PyTorch thread counts and a small 3-update fused AdamW state comparison
at 2/8/16 threads; a 2-rank Gloo test passed identity agreement, 8-vs-16
mismatch rejection, WORLD preflight, per-update thread verification and event
recording. The test fixture first failed when an input proof file was missing;
it passed after creating that fixture. These tests do not prove WORLD16 GPU
correctness or numerical equivalence of full training.

Both training nodes have 48 physical cores (96 logical CPUs) per NUMA node,
with four local GPU ranks sharing each NUMA CPU mask. OMP16 allows up to 64
intra-op threads per NUMA node, excluding auxiliary threads; contention and
higher memory pressure are possible. Controller `cpu.max` is only two CPU
cores, so controller throughput cannot predict training-node performance.
On this controller PyTorch used `MKL_NUM_THREADS` ahead of `OMP_NUM_THREADS`;
verify actual thread count on every rank every update. The observed OMP2
training ranks have `MKL_NUM_THREADS` unset and `OPENBLAS_NUM_THREADS=1`.
Keep MKL unset for both new arms, do not change affinity, and measure both
nodes' CPU utilization, cgroup memory/PSI/OOM, GPU memory and allocator retries.

## Before any future run

1. Wait for the currently running job to finish; check authoritative exits,
   all process trees, both nodes' eight GPUs and relevant device locks.
2. Stage the same new manifest separately for each unique attempt and node;
   verify every file against the manifest. Create fresh per-attempt credentials,
   local run paths, logs, ports and peer admission. Do not copy credentials or
   reuse stale `fresh-preflight`/admission/GO files.
3. Build independent launch wrappers for the new session IDs and source SHA.
   The old OMP2/OMP8 wrappers hard-code old session paths/source SHA and do not
   authorize or safely launch this new bundle. Require fresh node-local CPU
   proof, 16-GPU resource preflight, authenticated dual-node admission, all
   16 rank barriers, and all 16 per-update requested/actual thread events.
4. Run OMP8 and OMP16 on the same source/data and count effective tokens and
   model FLOPs with the identical previous estimator. Compare at least steps
   10–59, report actual loss/grad/routing drift and numerical limits, keep
   full raw logs, and audit both node exit statuses. Do not call a timed window
   normal completion if a monitor later terminates it.

No GPU has been used for this candidate. The existing tiny Megatron FSDP v2
test now accepts `FLASH_TINY_REFERENCE_THREADS=8` and
`FLASH_TINY_CANDIDATE_THREADS=16` (defaults remain 2 and 8), checks actual
thread events and compares clipped gradients, BF16 weights, FP32 master/m/v and
step. Run only after reserving two idle GPUs, with the pinned runtime and an
independent output directory; this tiny test is not a performance benchmark.
It has not yet run for 8/16. WORLD16 end-to-end correctness and MFU also remain
unmeasured.
