# Pre-registered WORLD16 expert-placement comparison

This is a no-checkpoint, random tiny-model numerical gate, not a 180B throughput
or MFU experiment. It uses 16 GPUs across two nodes, EP8/EDP2, Top-10 of 16
synthetic experts, BF16, 48 trunk layers and one MTP layer, two microbatches,
13 QSA losses, gradient clipping, the pinned Megatron FSDP v2 path and CPU
AdamW. QSA uses the tiny dense fallback. Actual pretrained weights, full-size
experts, Action58 distribution, save/resume, and performance are not tested.

The existing WORLD16 model/comparator are strengthened before running:

- Both modes use deterministic initialization keyed by parameter name and
  semantic owner. Comparison maps every expert projection by layer, original
  semantic expert ID, and EDP replica; each initial FP32 master shard must be
  bitwise equal. This checks the synthetic physical migration at the FSDP
  shard boundary, not real checkpoint import correctness.
- The frozen CPU Engram tensor SHA256 must match before and after each run and
  between corresponding rank runs. The comparator inventories all 49 layers,
  both expert projections, all 16 semantic experts, and both EDP shards.
- Before any GPU results exist, fixed aggregate relative-L2 limits are 5% for
  grads, 1% for weights and FP32 master, 5% for Adam first moment, and 10% for
  Adam second moment; grads/moments must have nonzero reference norms in each
  expert and nonexpert group. For each tensor, max-abs grad/first-moment error
  must be at most max(1e-6, 5% of reference max); second-moment error at most
  max(1e-10, 10% of reference max). FP32 master max-abs difference is at most
  0.0021. Both microbatch losses use max(1e-4, 1% relative); reported clipping
  norms differ by at most 5%. If any fails, diagnose; do not relax after seeing
  the result. These are diagnostic tolerances, not a production acceptance
  standard, and strict local checks may correctly reject a noisy BF16 run.
- Router hooks run in all 49 modules with expected GA/recompute call counts.
  CE, MTP and all 13 QSA sums/counts are separately compared, with the same
  loss tolerance. Every QSA indexer must have a nonzero gradient on at least
  one rank in each mode. Router counts alone do not establish per-token route
  equivalence; this check also cannot prove unrecorded full-size behavior.

The node guard holds both legacy combined GPU locks and per-GPU locks, checks
source/runtime proof, GPU idle twice before READY and once after GO, starts an
independent cgroup monitor before training, checks GPU usage during execution,
and tracks a coordinator heartbeat. Any failure, resource alert or stale
heartbeat terminates only the owned subprocess group, preserves logs and holds
locks until adopted descendants are reaped. A successful phase requires both
remote guard exits, no incidents, the local memory observer still alive before
cleanup, and an empty adopted process tree. GPU locks are cooperative, not
hardware reservations. The coordinator issues GO only after both READY files
match one unique session; if one side fails it notifies the other to abort.
Local CPU unit tests and two-node SSH CPU-only drills have exercised READY/GO,
normal exit and one-node failure followed by peer abort. The public pair CLI
rejects CPU-test guard results as successful GPU phase evidence. The drills
do not establish real NCCL behavior, GPU resources, or numerical correctness.

Preparation and execution once b07 and any other GPU job have completely
exited:

1. Build a bundle with `flash_next_expert_world16_bundle.py prepare`, using
   the same pinned Megatron revision, package runtime and HF configuration on
   both nodes. Verify the proof SHA256 and full source manifest on both nodes.
   The synthetic proof binds the *config*, not pretrained weights.
2. Confirm all target GPU locks and external compute processes are absent;
   verify local storage and host/cgroup headroom. Do not launch while b07 is
   alive or merely because one nvidia-smi sample is idle.
3. Start `run_flash_next_expert_world16_pair.sh` with a new controller state
   directory and unique port. It runs one phase only. First use `baseline`;
   require both source postflights and `pair-result.json` to report success,
   clean GPU release, and no live owned process. Then use `placed` with a new
   controller state directory/port; the coordinator verifies both baseline
   guard results before GO.
4. Collect both nodes' sixteen `baseline-rank*.pt` and `placed-rank*.pt`
   outputs into a fresh controller directory; verify byte hashes and complete
   unique rank inventories. Run `compare_flash_next_placement_world16.py`
   against the pinned `layout.json`. Preserve failures and full logs. A phase
   exit of zero is not a numerical pass: only a passing comparator establishes
   the limited synthetic gate.
5. Even if that gate passes, a fresh real 180B, fixed-data OMP8 A/B must be
   independently guarded and measured before reporting any throughput or MFU
   improvement. Real checkpoint migration/resume remains unsupported.
