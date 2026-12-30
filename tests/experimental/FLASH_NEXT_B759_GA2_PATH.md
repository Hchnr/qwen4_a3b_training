# 4K GA2 path from b759: prepared, not authorized or measured

The intended workload is 16 H100, BF16, real fixed Action58 samples with
packing/padding and no truncation, physical sequence 4096, MBS1/GBS32/GA2,
Megatron FSDP v2 EP8/EDP2, true Top-10, all trainable components except frozen
Engram table, CPU AdamW with 3 GiB bucket, CE64 and main/MTP head recompute,
no checkpoint. A GA2 update is not two GA1 optimizer updates.

b759 was 4K GA1/GBS16, CE64 and head recompute, with synchronized cache
reclaim just before the token all-reduce inside the pinned finalizer. Its 16
ranks passed that collective once; device free median rose 8.951 to 20.392
GiB, but memory PSI/cgroup guard stopped both nodes before an optimizer update
and exits were 143. This is not a 4K GA2 fit, stable-step, MFU or OOM fix.
Those numbers must not be transferred to the earlier-finalize candidate at
`hcr/flash-next-finalize-cache-1230`.

`tools/flash_next_b759_token_boundary.py` and
`tools/flash_next_b759_pinned_finalizer.py` are byte-identical to b759's two
experimental modules, respectively SHA-256
`659caaee2f1b799a6e17baf5cf72134fec98452410797ca92958faf90a356b9f` and
`d4762381d63d34036fad3e0bf0eae5ac15cf4639198b361cbe6dee805a14c915`.
The latter enforces pinned finalizer SHA
`bed6e8bfde238af8fbd9056ac995dc5e82e27eeeb6848440e145b95b082a14b5`
and substitutes one all-reduce call only. The opt-in installer additionally
checks the training config binds that exact function. No production launcher
imports this installer. Its `observe` and `reclaim` modes synchronize in the
same positions and differ only in empty_cache. CPU tests run the extracted
actual pinned finalizer function with simulated FSDP, reductions, and token
scaling: they check identical model/collective order, result and failure
propagation. These tests do not establish CUDA correctness or performance.

This worktree descends from the GA2 data-audit branch and is **not** the b759
training source: the latter contains `head_recompute.py` and different
`train.py`, `vl_model.py`, `chunked_ce.py`, `forward_step.py`, `loss_step.py`
and `mfu_runtime.py`, while this worktree includes a separate, disabled
`supervised_heads.py` optimization. Do not copy just a mode flag and treat the code
as b759. Assemble a fresh reviewed source snapshot from b759's exact production
code and independently integrate the GA2 audit; compare all changed Python
files, runtime settings and pinned Megatron source, regenerate all manifests,
bind per-rank config and perform fresh no-save proof and WORLD admission.
Checkpoint algorithm bindings must remain unchanged. The old GA1-only launcher
must continue rejecting GA2 until its GA2 admission is actually implemented.
The b759 boundary flushes its JSONL record in a `finally` block; a logging
failure there can mask an earlier collective exception. Preserve the original
code for the measured-boundary comparison, and use rank/launcher and driver
logs to diagnose any missing record or logging failure; it is not a clean pass.

Sequence after the currently running GPU and shared-I/O workload has ended:

1. On CPU, validate the full same-source 60-update GA1 and GA2 WORLD16 fixed
   Action58 audit from `tools/flash_native4k/GA2_AUDIT.md`: each rank's 60 GA1
   packs must match its first 60 GA2 packs, and all 120 GA2 packs per rank must
   pass token/label/mask/image/grid/segment/padding checks and all 15 global
   denominators. Manifest, fingerprint, node-exit and no-truncation checks are
   mandatory. This is a data gate, not a gradient or training gate.
2. For same pinned head/CE source on locked tiny GPUs, predeclare bitwise
   equality across observe/observe A/A and observe/reclaim A/B for all sampled
   loss terms, token counts, gradients, parameter shards and CPU Adam
   master/m/v/step over multiple GA2 updates. Verify identical collective
   sequence, all rank exits 0, no NaNs/skips, equal pre-collective token count
   and all-reduce/gradient scaling, source/input identity and cache-boundary
   event count. If A/A fails, do not relax the threshold. For GA2 vs an
   independently normalized batch reference, separately retain the previously
   declared 5% grouped-gradient relative-L2 exploratory threshold; it is not
   bitwise equality or a 180B convergence guarantee.
3. With 16 fresh GPU locks, validated proof/data/config and identical host
   guards, run a short GA2 12-step observe/reclaim comparison at the *same*
   token boundary, then a fresh 60-step measured run only if all ranks complete
   and safety checks pass. The existing b759 profiler only accepts reclaim and
   12 steps: changing that launcher and verifying its exit collection is work
   still required, not something this branch silently performs.
4. Collect every rank's pre/post allocator counters, retries/OOM, CUDA free,
   timestamps, all-reduce count, CUDA/NVML peak, loss/gradient/skip and both
   nodes' cgroup current/anon/file/shmem, memory/I/O PSI and exit statuses.
   Abort on a CUDA OOM, non-finite values, any skipped update, broken collective,
   missing rank record, collision, host memory abort, or guard failure. As an
   initial conservative operational threshold, require every rank to have at
   least 2 GiB CUDA free after reclaim at each logged boundary, and no OOM;
   this cannot guarantee headroom at unobserved phases. Keep the original
   memory-PSI and cgroup protections; do not loosen them to reproduce b759.
5. Calculate effective token/s and MFU from the actual 10–59 trace and
   unchanged estimator. Record overhead from the matched observe/reclaim
   runs, including synchronization and cache refill effects. Report GA2 as a
   changed global batch and conditional on actual rank completion; no physical
   throughput, speed estimate, or failed partial trace is a measured MFU.
