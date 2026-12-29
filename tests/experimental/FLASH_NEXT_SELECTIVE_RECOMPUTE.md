# Flash-Next selective activation recomputation candidate

This is an opt-in candidate, not a measured performance result or a production
checkpoint/restart validation. Default settings preserve the existing hook and
fingerprint. With activation recomputation enabled for Flash-Next:

- `flash_recompute_stride = 2` checkpoints every second eligible decoder layer,
  in decoder order. PLE layers remain eager; QSA layers may be checkpointed and
  continue returning their auxiliary loss.
- `flash_recompute_vision = false` and `flash_recompute_mtp = false` separately
  disable replay for those components. Defaults remain true. Change one setting
  per comparison to identify the effect and memory cost.

The native FSDP collector sees conservative full-recompute metadata for the
decoder; this implementation does not assert that communication or performance
is optimal. Actual CUDA/FSDP replay, device memory, numerical gradients, loss,
optimizer state and restart must be validated before use. The CPU contract test
exercises pinned checkpoint RNG transport via a CPU analogue and verifies loss,
gradients and hooks; it is not a CUDA or WORLD16 test.

Compare against the same 2K BF16 Action58, EP8/EDP2, GBS/GA, data identity,
source/proof, monitoring and MFU instrumentation. Record all-rank allocated,
reserved, allocator retries, host memory and elapsed time. The GA1 run measured
rank 0 peak allocated 61,315 MiB and reserved 78,296 MiB on an 81,559 MiB device;
reserved includes reusable cache and does not prove either fit or OOM. Start
with a short, bounded no-checkpoint capacity test under the existing safeguards,
then measure a warmed-up window. Recompute time remains in the MFU denominator;
do not count replay operations in useful model FLOPs.
