# Static expert placement: EP8 / EDP2 tiny test preparation

This is a preparation document; **the WORLD16 test has not run**. Do not run it
concurrently with a full-model job. The existing EP4 two-run test took about
1:58 for baseline, 1:57 for placed and 6 s for comparison, excluding setup;
there is no measured timing for this two-node version or a guaranteed 5-minute
completion. Coordinate the full 16-card reservation with the launcher owner.

## What changes from the verified EP4 test

`flash_next_placement_world16_probe.py` uses the same 48-layer synthetic
Flash-Next builder, true Top10, TE grouped experts, vision/MTP/13 QSA losses,
GA2, BF16, recomputation, Megatron FSDP v2, forced gradient clipping and CPU
AdamW. It requires two hosts × eight GPUs, WORLD16, one EP8 group per host and
one EDP2 group spanning hosts for each local expert rank. It explicitly checks
the actual groups before model construction; rank-local expert initialization
is seeded with `rank % 8`, so corresponding EDP replicas start with identical
weights. Engram rows still use global rank. Real data, genuine HF checkpoint
replay, training convergence, checkpoint/resume, full-size memory and MFU are
not tested.

The companion comparator reads all sixteen rank artifacts from each run. Expert
keys include semantic ID **and EDP replica**: FSDP's EDP2 sharding can give
replicas different local portions, so replicas must not be folded together.
A CPU test, `tests/unit/test_flash_next_expert_world16_comparator.py`, confirms
that corrupting only the second replica is detected. This CPU test does not
exercise GPU, NCCL, or a real WORLD16 program.

## Resource and storage admission

- Each host needs 8 free H100s, no compute apps and no owner/lock conflict;
  the preflight and node launcher must retain locks for the whole two-run test.
  Capture both nodes' GPU UUIDs, free memory, process membership, CPU memory,
  cgroup headroom, PSI and available local `/tmp` space immediately before start.
- Stage the exact same source snapshot, scripts, pinned Megatron runtime and
  16-expert/EP8 layout on both nodes. Compare complete file SHA manifests and
  layout SHA across hosts, using identical layout paths where required. The
  runtime `/tmp/qwen4-kickoff-megatron` and shared Python venv must be readable
  on both nodes. The pinned HF `config.json` is read only to create the proxy;
  no 180B weights are loaded by this test.
- Each node writes *only its own* rank 0–7 or 8–15 files to local `/tmp`; two
  distinct baseline/placed logs and exit codes per node must be retained. The
  EP4 artifacts were 132 MiB/rank/run; this is not a WORLD16 peak forecast.
  Reserve at least several GiB local disk per node plus collector space; do not
  write the test's 32 large per-rank artifacts directly to the intermittently
  ENOSPC shared filesystem. Collect after both nodes stop, check every file's
  node-local SHA against collector SHA, then merge rank files into a new local
  comparison directory. Retain the original node-local results.
- Use a unique rendezvous port and one job identity, `torchrun --nnodes=2`,
  `--node_rank=0/1`, `--nproc-per-node=8`, EP8/EDP2. Launch fresh baseline and
  placed sequentially; start the second only if *both* baseline exits are 0.
  Do not restart from a failed or timed-out observer without checking the same
  launcher's processes, log and authoritative exit state on both nodes.
- Use bounded whole-job timeout and per-rank supervisor. Any OOM, CUDA/NCCL
  failure, node death or partial migration invalidates the complete run. After
  an error, never reuse the modified model, never publish a checkpoint, and
  stop only the verified process group belonging to this run. Include the same
  strict memory/PSI monitoring as other local diagnostic jobs.

Use the semantic permutation `[15,0,14,1,13,2,12,3,11,4,10,5,9,6,8,7]`
partitioned into eight ordered groups of two for *every* `trunk.0`–`trunk.47`
and `mtp.0`; save a JSON artifact with `ep=8`, `num_experts=16`, and the
`expert_mapping_hypothesis` mapping. Hash the file and pass its exact digest.
This is a correctness permutation, not the real-workload optimized layout.

After verified dual-node exits, collect 32 `.pt` files, 32 rank reports, four
logs and four exits. Run `compare_flash_next_placement_world16.py` on the merged
local directory. Check inventory, finite losses/gradients, loss tolerance,
pre-clip global norm, evidence clipping actually fired, all local expert and
other optimizer-owned states, per-replica semantic mapping and recomputation
hook counts. The aggregate 5% relative gradient threshold is not a per-tensor
proof. Save both original values and the comparison result.

## Separate 180B diagnostic admission

Successful tiny testing is necessary but not sufficient for a real 180B
placement comparison. A separate job must bind an actual 512-expert/EP8 layout
SHA, source/proof/config snapshot and real Action58 data on both hosts; use
fresh verified HF replay and the guarded `--memory-diagnostic --no-checkpoint
--diagnostic-local-output` path. The installer runs after HF replay, before
FSDP/optimizer; native checkpoint save/resume/export remain prohibited.

Actual local fc1/fc2 experts have 3,276,800/1,638,400 BF16 elements. The
migration prototype allocates send+receive one parameter group at a time:
~800/400 MiB per GPU, respectively, in addition to existing parameters, NCCL
and fragmentation. These are sizes, not measured real pre-wrap peaks. Both
ranks/nodes need fresh pre-wrap headroom and tested OOM/monitor behavior.
Profile the router column reindex overhead, expert communication and the
migration startup cost; compare measured effective MFU and latency over a
matched window. A layout from the tiny repeated sample can become stale and
is not a demonstrated throughput gain on other data.

## Prepared bundle and launch interface

An identical prepared bundle was staged and verified, without using GPUs, on
both nodes at `/tmp/flash-expert-world16-ready-v2-1230`. The synthetic bundle
proof SHA256 is `3aed489514a4e6927df3730dde04570ea4e5eb9039e0f2d124ba219d0e560593`;
its layout SHA256 is `92e293b62bcbe85f929d8e249d13284f60f0478633ae3de4c8bde060bf191e36`.
Both nodes verified the same pinned Megatron revision, package versions, source
manifest, layout and HF config. This is a *synthetic test reproducibility
manifest*, not a weight-import proof. The previous v1 bundle is superseded.

After the launcher owner confirms all 16 devices are free and selects an unused
rendezvous port, the controller can launch each phase explicitly, e.g.:

```bash
export FLASH_WORLD16_MASTER_HOST=root@172.24.142.49
export FLASH_WORLD16_WORKER_HOST=root@172.24.245.158
export FLASH_WORLD16_BUNDLE=/tmp/flash-expert-world16-ready-v2-1230
export FLASH_WORLD16_PROOF_SHA256=3aed489514a4e6927df3730dde04570ea4e5eb9039e0f2d124ba219d0e560593
export FLASH_WORLD16_MASTER_ADDR=172.24.142.49
export FLASH_WORLD16_MASTER_PORT=29883  # example only; check that it is unused
export FLASH_WORLD16_PHASE=baseline
export FLASH_WORLD16_PAIR_STATE=/tmp/flash-expert-world16-baseline-control-UNIQUE
bash "$FLASH_WORLD16_BUNDLE/run_flash_next_expert_world16_pair.sh"
```

The pair script validates both staged bundles and launches the selected phase;
each node checks and locks all eight devices, rejects low disk space and
repeated phase directories, and records an authoritative local exit. It does
not retry or kill unrelated jobs. If and only if *both* baseline exits are 0,
select `FLASH_WORLD16_PHASE=placed`, choose a different new
`FLASH_WORLD16_PAIR_STATE` and a free rendezvous port, and run the pair script
again. On an SSH interruption inspect each node's actual process/phase exit and
logs before any decision; the script cannot prove peer failure solely from a
lost SSH session. The phase runner has a 900 s timeout.

Neither a pair of zero exits nor the bundle proof establishes numerical
correctness. Collect the node-local rank files with SHA verification and run
the comparator on the merged collector directory as described above. Bundle
verification, shell syntax, CPU comparator and tamper rejection were tested;
the paired launcher and WORLD16 GPU probe have not been executed.
