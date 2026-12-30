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
