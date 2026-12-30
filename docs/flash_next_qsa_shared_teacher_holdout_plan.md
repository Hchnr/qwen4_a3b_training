# Preregistered shared-teacher numerical exploration

This is a **second, exploratory numerical assessment**, not a replacement for
the existing bitwise gate. The latter failed and model training stays hard
disabled. No tolerance is to be changed after inspecting these results.

## Fixed inputs and paths

Use one H100 and 16 independent synthetic inputs labelled `rank_proxy=0..15`,
with seeds 11017..11032 (none used in previous candidate tests). These labels
do not represent real ranks, distributed execution or FSDP. The same exact
input goes to A/A, B/B, and A/B; both repeated arms must be bitwise identical.
Exercise BF16 and FP32 input, explicit TF32 on and off, and MTP false and true.
Each input is a 2048-position pack with one of these four fixed geometries:

| Physical segments | Valid prefix per segment |
|---|---|
| 701, 545, 802 | 701, 545, 0 |
| 1001, 1047 | 1001, 917 |
| 3, 509, 760, 776 | 3, 509, 760, 0 |
| 1459, 542, 47 | 1459, 542, 0 |

Rank proxy `r` uses geometry `r % 4`. Query heads 24, KV heads 2, dimension
256, indexer 4×128, block size 4, budget 2048 and query chunk 64. Inputs and
projections are random synthetic tensors, not real vision, model or examples.
Decode the actual pinned Megatron shape-only dense selection singleton using
the existing project decoder; compare every selected index and causal count
against an independent CPU-generated expected list, including MTP final-token
exclusion, padding, masked slots, partial blocks and document boundaries. The
candidate must fall back for non-dense native selections; this separate
experiment exercises only the observed native all-selected dense path.

## Fixed exploratory criteria

The pre-existing project QSA FP32 unit test uses scalar KL `atol=1e-6,
rtol=1e-5` and gradient `atol=1e-5, rtol=1e-4`. Apply these elementwise to
FP32-input cases. Apply the same scalar KL limits to BF16-input cases, since
the loss reduction is FP32. For BF16 gradient elements use the project's tiny
recompute exploratory limits `atol=0.002, rtol=0.05`; also cap each Q and K
gradient relative L2 error at `0.007`, conservatively above the prior tiny
FSDP run's 0.00651 relative L2. For FP32 gradients cap relative L2 at `1e-4`.
Use `||a-b||₂ / max(||a||₂, 1e-12)` and for each element require
`|a-b| <= atol + rtol*|a|`; report max absolute, max normalized error, relative
L2, violating elements and count. No percentage of violations is accepted.
Require finite KL and gradients, exact metadata, and bitwise A/A and B/B in every
case. Failure of any condition is a failure of this exploration, preserved as such.

This choice reuses published project tolerances as fixed engineering criteria;
they are not a proof of convergence or safe optimizer updates. The usual FP32
dot bound uses `gamma_d=d*u/(1-d*u)` with unit roundoff `u=2^-24`, giving
`gamma_256≈1.53e-5` under its standard assumptions. TF32 multiplication, BF16
rounding, softmax and the KL normalization violate or amplify that simple bound;
near-zero gradients make pure relative error ill-conditioned. Hence absolute
and relative elementwise limits and a separate global L2 cap are reported, and
none is a mathematical end-to-end error bound.

Summarize per-proxy ranges and worst case, preserving each run's raw result,
precision settings and exact seed. Do not report MFU or treat a synthetic
single-card result as actual WORLD16 performance, real-rank statistics, real
FSDP correctness, or approval to train.
