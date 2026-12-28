# GDN layout kernel investigation

Read-only analysis, no new GPU work. The current 16K screening recipe is
`core24-attn8-headag`, so all 24 GDN cores are checkpointed. The 8-rank
non-profiler run is 46.263% MFU after vision-stem correction, but full-model
numerical equivalence remains open. The profile is a separate sampled run,
not that throughput measurement.

## Observed kernel neighborhoods

For every `l2norm_fwd_kernel` on its actual CUDA stream, inspect the immediately
preceding kernel and subsequent kernels up to `tilelang_chunk_local_cumsum`.
There are 192 such neighborhoods per step: 24 GDN layers × 4 microbatches ×
(original forward + core replay). Each neighborhood contains one
`clone_split_with_sizes_view` before L2Norm, two `clone_split` after, and one
each `clone_view` and `clone`. The association of the last four copies with
Q/K, V and gate follows operation order in `_prepare_grouped_inputs`, but the
kernel names alone do not prove which logical tensor each touches; confirm with
NVTX/shapes before implementation. The time is summed kernel duration, not an
end-to-end speedup. `without NCCL` subtracts the union of concurrent NCCL
kernel intervals; changing kernel scheduling or contention can change both.

| Profile, rank, step | pre-QK / split-QK / V-like / gate-like ms | sum ms | sum not overlapping NCCL ms |
| --- | --- | ---: | ---: |
| current, rank 0, 5 | 18.51 / 18.87 / 18.36 / 18.59 | 74.33 | 17.20 |
| current, rank 0, 6 | 18.47 / 18.86 / 18.55 / 18.59 | 74.47 | 15.92 |
| current, rank 6, 5 | 17.82 / 18.34 / 17.85 / 18.03 | 72.04 | 8.79 |
| current, rank 6, 6 | 17.52 / 18.17 / 17.77 / 17.99 | 71.45 | 8.66 |
| older core24, rank 6, 5 | 18.48 / 18.75 / 18.45 / 18.71 | 74.39 | 19.32 |
| older core24, rank 6, 6 | 18.52 / 18.84 / 18.27 / 18.51 | 74.14 | 21.11 |

Current input: `master-profile-16128-core24-attn8-headag-rank06-1229a-rank{0,6}-analysis/profile.sqlite`;
script `tools/analyze_current_gdn_layout.py`. The older input was
`worker-profile-16128-flashqla-core24-recovery1741-rank6-analysis/profile.sqlite`.
The sampling boundaries are the NVTX action58-update markers; rows are device
kernels fully within a marker. Step 5/6 are not sufficient to establish an
8-rank step-time benefit. Any prior trace assignment by source rank may be
wrong after image balancing; this inspection uses actual GPU stream ordering and
does not assign input geometry from source rank.

## Old failure and a distinct experiment

The prior `fused_gdn_input` called Megatron
`FusedPreGatedDeltaRuleFunction`, already a custom autograd function. With the
Triton call captured, the pinned Inductor read/write analysis copied and wrote
back the approximately 380 MiB QKVZBA projection three times, with 49–60
allocator retries/rank and 18.966 s/step. Putting the existing native fused
entry behind `torch.compiler.disable` removed those warnings, but still gave
12.745 s/step with 28–40 retries, vs 8.169 s/step unfused. The compiled-boundary
CPU contract only establishes that its fake inner callback observes
`torch.compiler.is_compiling() == False`; it does not prove the real CUDA graph
has no later clones or allocations. The old path used cuDNN GDN, not today's
FlashQLA, and its native fused forward explicitly expands 16 Q/K heads to 32.
It also uses custom convolution and several side streams. The failure cannot be
attributed to any single one of these differences without a controlled test.

A new, lower-priority design would leave the proven CUDA causal convolution and
FlashQLA recurrence intact, and replace only the input layout/normalization
piece with an explicitly `torch.compiler.disable`-bounded custom autograd
operation. It would read native convolution output and projected gate, produce
independent contiguous compact Q/K (16 heads), V and gate, and preserve the
same BF16 intermediate rounding. Backward must restore the original Q/K
L2Norm gradient and combine V/gate gradients into the projected input without
extra whole-projection clones. Avoid calling the nested `jit_fuser` (which is
`torch.compile` in the pinned Megatron) inside the boundary. This is a design
proposal, not proof that Inductor won't copy: use a profiler to count and size
clones, and inspect `torch.compiler.is_compiling()` in actual forward, backward
and activation replay. `torch.compiler.disable` controls capture at its entry,
but cannot itself guarantee there are no downstream copies, allocator pressure,
stream hazards or performance regression. Merely reusing the prior fused
function or adding a custom Function wrapper is insufficient.

Gate on a real 16,128-token THD snapshot, randomized offsets and no cross-doc
leakage; compare outputs, all input and conv/A_log/dt_bias/other parameter
gradients, GA4 accumulation and multi-step FSDP2 GPU FP32-master AdamW. Check
aliased views, output lifetimes, exact BF16 cast and norm epsilon, allocator
retries and each rank. Compare raw rank 0/6 traces and same-pack 24-step MFU
only after correctness. The removable copy sum is not the upper bound on net
step savings: the replacement kernel must still perform copies and L2 math,
and the 74ms mostly overlaps NCCL. There is no evidence it saves 50ms/step.
