# Preregistered QSA shared-teacher 2K MFSDP tiny experiment

Purpose: observe a candidate only in a synthetic tiny test. The existing
bitwise gate has failed in prior experiments and no production training path
may enable shared teacher. No result here is full-size training or MFU.

Use one machine, two H100s, EP1/DP2, 48-layer random proxy, BF16 Float16Module
inside Megatron MFSDP v2, frozen Engram, genuine Top-10, 13 trainable QSA
indexers, synthetic image input and activation replay. Fix physical length at
2048, with real document segments 701 and 545 followed by 802 padding slots;
do not truncate. Position IDs reset at the second document. Raise the proxy's
indexer budget from 64 to the release's 2048 with block size 4 and
`qsa_force_sparse=False`; preserve all other proxy dimensions. For TP=CP=1,
pinned `_can_skip_indexer` has shape-only upper bound 2051, so 2048 is within
the source-level condition. This is **not** proof of a runtime backend.

Four separately guarded arms A1, A2, B1, B2 use the same source, seeds, local
rank inputs and initial weights. Test-only injection switches a private copy of
the existing baseline/candidate QSA loss function; no production module or
training guard changes. Both candidate and baseline must use the exact native
`_DENSE_QSA_SELECTION` singleton, the dense implicit KL path, and one actual
native dense-child call for all 13 forward and 13 replay observations per rank.
Each rank must observe BF16 Q/K inputs, TF32 settings, 2K shape and expected
document geometry; any mismatch aborts that arm and is not a performance result.
Record loaded source hashes, input/initial weights hashes and per-rank outputs,
13 KLs, complete named gradient shards and CUDA allocator peaks. No optimizer
step, save/resume or throughput comparison is required.

First require A1/A2 and B1/B2 bitwise equal in each rank, including loss outputs
and all trainable gradient shards; otherwise fail the A/A repeatability gate.
Next report A1/B1 **bitwise equality independently for each tensor**, with all
failures retained. Separately use prior BF16 tiny project engineering limits:
each gradient element `abs(error) <= 0.002 + 0.05*abs(reference)` and global
gradient relative L2 `<= 0.007`; scalar QSA KL uses `atol=1e-6, rtol=1e-5`.
Report per-rank loss and QSA/indexer weight-gradient maxima, relative L2 and
violating elements, finite/nonfinite counts, names and empty shards. MFSDP main
gradients are FP32 tensors derived through BF16 computation; the chosen BF16
limits are an exploratory comparator, not an FP32 rounding guarantee. Report
the alternative project FP32 QSA-gradient comparator (`atol=1e-5`, `rtol=1e-4`)
separately for indexer gradients. Do not relax any threshold after the run.
True 2K sentinel/backend failure, OOM or repeated-run instability must remain
visible; do not fall back to 96 tokens or alter budget to claim success.

Only launch on two idle, locked cards with sufficient host/GPU memory; preserve
authoritative exits and complete logs. If any arm fails, diagnose and record;
do not launch a new attempt without a reason. A successful exploratory test
cannot override the earlier bitwise failure or enable training.

## Partial run, 2026-12-30

On master GPU 2/3, the A1 test-only baseline arm completed on both ranks with
exit 0. Each rank recorded physical length 2048, valid length 1246 and segments
701/545/802. Across 13 QSA modules and their activation replays, all 26 calls
per rank passed the hard identity check for the actual pinned
`_DENSE_QSA_SELECTION`, the dense implicit KL route and exactly one
`TEDotProductAttention` dense-child invocation. All observed index Q, document
index K and teacher Q/K tensors were BF16; matmul TF32 was enabled. Peak
PyTorch allocated memory was 0.822 GiB per rank. This is a 48-layer small random
proxy with reduced widths, not the full-size model, and it makes no claim about
which CUDA kernel TE chose.

At the request to prioritize the 16-GPU MFU run, A2 was stopped by a verified,
targeted TERM to its own guard. Its two child exits were -15, the guard reported
its process tree empty, and GPU 2/3 and all associated locks were verified free.
There was **no completed A/A comparison, B arm or A/B numerical result**.
The earlier strict bitwise gate failure still stands and production enablement
remains prohibited.

The executed code is `8f3143c`; source manifest SHA-256 was
`0967ed4d1863dc651c65290a0d38f1b25805d638f6a08b896b9bb29cd92618b6`.
Partial logs, the complete source bundle, guard state and hashes of A1's raw
loss/gradient tensors are archived at
`outputs/flash-next.bbCEKuZ4/runs/qsa-teacher-mfsdp-2k-partial-20261230.tar.gz`,
SHA-256 `0776c39d24cf0952fb0b6c596250d108be29c179830898f7843d3b8503e0a4a9`.
The raw tensor files themselves remain node-local under
`/tmp/qsa-teacher-2k-mfsdp-audit-1230/a1/` and are excluded from that archive.

## A/A, B/B and A/B result, 2026-12-30

A fresh two-GPU run completed the 2K synthetic BF16 MFSDP tiny comparison.
Both ranks in A1, A2, B1 and B2 exited 0, with empty guarded process trees;
target GPUs and all cooperative locks were subsequently verified free. The
original A/A comparison process created one Python bytecode file in the source
bundle. The B1 source guard correctly rejected that unmanifested file before
starting a rank. After preserving this failed attempt, the single test-owned
bytecode file was removed, bytecode generation disabled, and the original
126-file manifest revalidated before B1/B2 ran in a new directory. A and B
used the same source manifest, model/input seeds and test-only injection.

Each of the four real model arms observed the actual native dense sentinel,
dense implicit KL and TE dense child for all 26 QSA forward/replay calls per
rank, with BF16 index and teacher tensors and TF32 matmul enabled. A/A and B/B
were each bitwise equal on both ranks for all saved losses and 2,514 gradient
shards per rank. Their initial parameter/input hashes and QSA metadata matched.
The separate A/B comparison retained both preset gates:

| Rank | Original bitwise A/B gate | Separate BF16 exploration gate | Details |
|---:|---|---|---|
| 0 | **Fail** | Pass | The third QSA KL sum differs by 6.103515625e-5 (552.4610595703125 vs 552.4611206054688); all gradient shards are bitwise equal. All 39 indexer shards on this rank are empty. |
| 1 | **Fail** | Pass | Loss tensors match; two nonempty FP32 indexer QK-projection gradient shards differ in 50 elements. The indexer aggregate relative L2 error is 2.0116051704913373e-5. |

Rank 1's trunk layer 31 indexer QK-projection gradient differs in 2/12,288
elements, maximum absolute error 9.5367431640625e-7. Its MTP indexer
QK-projection gradient differs in 48/12,288 elements, maximum absolute error
6.103515625e-5. Both gradients are **FP32 shards produced by BF16 model
computation**. Neither rank has an element outside the preregistered BF16
gradient tolerance, and all QSA KL sums meet their scalar tolerance. The
separately reported stricter FP32 elementwise comparison has 14 violations,
all in the MTP indexer shard. The process comparison exited 1 because the
original bitwise gate failed; the exploratory pass does not override it.

This is a reduced-width random proxy, synthetic data and a single forward /
backward, not full-model training, convergence validation, or an MFU or
throughput result. The candidate remains disabled in production. The
byte-for-byte source bundle, all guard/arm logs, repeat and A/B comparisons,
and SHA-256 values for raw loss/gradient tensors are archived at
`outputs/flash-next.bbCEKuZ4/runs/qsa-teacher-mfsdp-2k-aa-bb-20261230.tar.gz`,
SHA-256 `06d08054d550972d2393db4f40739109efcce16d2a956167e0e7a8f8700cef09`.
The raw approximately 59 MiB gradient shards remain on master under
`/tmp/qsa-teacher-2k-mfsdp-audit-1230-a02/` and
`/tmp/qsa-teacher-2k-mfsdp-audit-1230-a03/`, and are excluded from the archive.
