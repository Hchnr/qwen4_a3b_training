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

## Results, 2026-12-30

The preregistration above was committed as `cd137e8` before these runs. Four
separate H100 processes each ran 16 synthetic rank proxies × MTP off/on.
All 128 cases had matching native dense IDs and causal counts, finite values,
and bitwise A/A and B/B repeats; **all 128 A/B comparisons failed the original
bitwise gate**. The predeclared *separate exploratory* conditions yielded:

| Input / TF32 | Exploratory failures / 32 | Per-proxy max KL absolute error range | Per-proxy max Q / K grad absolute error range | Per-proxy max Q / K grad relative L2 range |
|---|---:|---:|---:|---:|
| BF16 / on | 0 | 0 | 6.10e-5–4.88e-4 / 0–1.95e-3 | 4.72e-6–3.39e-5 / 0–1.03e-4 |
| BF16 / off | 0 | 0–1.22e-4 | 6.10e-5–2.44e-4 / 0–1.95e-3 | 4.01e-6–1.96e-5 / 0–9.48e-5 |
| FP32 / on | 32 | 0–9.77e-4 | 2.82e-5–9.59e-5 / 5.73e-5–1.89e-4 | 4.13e-5–7.21e-5 / 3.12e-5–6.82e-5 |
| FP32 / off | 0 | 0–1.22e-4 | 4.47e-8–7.45e-8 / 1.79e-7–2.98e-7 | 9.43e-8–1.11e-7 / 9.96e-8–1.09e-7 |

For each proxy, the table first takes its larger error across MTP off/on, and
then reports the range of those 16 proxy maxima. K maxima also span the pack's
individual document K tensors. The `FP32 / on` failure was elementwise: all
32 cases had Q and K violations, totaling 29,234 Q and 17,017 K elements;
maximum normalized elementwise errors were 5.19 and 12.59 times their
predeclared allowances. KL itself met its exploratory bound in every case.
No threshold was changed. BF16 input's acceptance here is not evidence about
the actual model dtype or a license to enable the optimization.

Each case's recorded 0.083–0.416 seconds includes four forward/backward
evaluations, comparisons, copies and synchronization; it is **not** a training
or kernel benchmark. Maximum allocated memory was 566.65 MiB for BF16 and
528.30 MiB for FP32, including both test arms and metric tensors. Runtime
logs, seeds 11017–11032, each proxy's full error report, actual TF32 settings,
exit codes and source bundle were archived at
`outputs/flash-next.bbCEKuZ4/runs/qsa-shared-teacher-holdout-20261230.tar.gz`,
SHA-256 `45c73ffa2b91a95a74920ed3700303d40b7ca228d176974c0667670be43114c6`.

Prior real training QSA runtime traces record shapes and selection metadata,
but not the actual `index_q` or `index_keys` dtype after projection and norm.
The BF16 model setting alone does not establish those tensors' actual dtypes.
Future real-model tiny A/A and A/B must record both tensor dtypes per rank,
along with selection, KL and indexer weight gradients, before evaluating this
candidate. Model use remains blocked pending the original gate and true FSDP
validation.
