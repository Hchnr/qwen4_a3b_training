# 3K packed QSA research contract

This is an isolated, default-off synthetic test, not a training recipe or MFU
measurement. It combines the historical guarded packed shortcut with a
separately existing implicit-dense KL path. A uses native selection and explicit
selected-block KL; B uses the shortcut and implicit-dense KL. The paired result
cannot isolate their individual effects.

Input: physical segments 1101/843/612/516, final segment padding. Fixed BF16
seed, 48 tiny layers, real 12 trunk and one MTP QSA, Megatron FSDP v2,
EP1/DP2, transformer-engine dense attention child, activation replay.
Observe every selection and attention flag; record 13 losses, all shard
gradients, nonzero QSA indexer component gradients, peak allocated/reserved,
and no torch.compile at model level. TE-internal kernel/fallback is explicitly
unknown; a dense child hook does not prove the inner TE kernel. There is no
optimizer step, real data, 16-rank topology, or performance/MFU estimate.

Run A1/A2/B as separate processes with identical inputs/weights. Accept only
bitwise A/A and A/B losses and gradients after all path/invariant checks.
The reference CPU contracts cover model config factory/adapter and FP64 KL
on the same 3K segmented geometry, including MTP tails and padding eligibility.
The CPU config contract patches final model construction; it does not verify
the 13 actual attention flags, which are asserted in each GPU arm.

The copied supervisor acquires per-device and pair locks, checks NVML idle,
pins and supervises its own ranks, retains the monitor until descendants are
reaped, and fails unless ECHILD is observed. Locks are cooperative. Build an
immutable source-hashed node-local bundle with prepare_bundle.py; run guard
start.sh with bash and its manifest hash. Recheck both nodes and all locks
before starting. Never launch this against an occupied 16-GPU training job.
