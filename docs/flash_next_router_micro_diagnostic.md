# Flash-Next router microbatch diagnostic

This is a default-off research diagnostic for the c26 router callback. It is
not a performance optimization or acceptance evidence. Enable it only for a
fresh, node-local, no-save Flash-Next memory diagnostic with WORLD16,
TP1/PP1/CP1/EP8/ETP1, and `train.router_metrics_interval > 0`:

```bash
export QWEN_FLASH_ROUTER_MICRO_METRICS=1
```

The existing router observation interval decides which optimizer steps are
sampled. Absence or `0` disables the feature; any other value is rejected.
The enabled state is added to the normal run snapshot, so the existing
node-local WORLD identity check can reject mixed configuration. The feature
does not add a distributed collective or change model routing, optimizer or
the existing aggregated router record. The existing launcher's preflight,
identity, proof and fresh replay checks still apply; they are not replaced by
this diagnostic.

Each sampled original router forward (activation recomputation is excluded)
uses the existing callback's per-layer slot index and staged batch to capture
fixed-shape device counters. At sampled step end, counters are copied to host
and written as a separate node-local 0600 JSONL file under
`router_micro_metrics/dp_rank_XXXXX.jsonl`. Each record gives iteration,
WORLD/DP rank, layer and microbatch slot, physical/non-padding/eligible token
counts, the observed expert count and top-k, per-expert assignment counts, and
invalid physical token row counts. Registration rejects routers other than
the actual 512-expert/Top-10 configuration.
It never stores inputs, labels, sample IDs, per-token routing maps, or tensor
contents. For trunk layers, eligible is the non-padding prefix. For `mtp.0`,
eligible also excludes the last position of each real packed document; its
non-padding counts do **not** exclude those positions.

The observations describe router output only, not dispatch execution, true
GPU/communication completion, GEMM latency, or an MFU measurement. A zero
invalid-row count checks the returned map only. The file records WORLD/DP
rank, not verified EP-group membership or physical device topology; capture
the actual topology separately before grouping counts. Prefix lengths come
from the existing staged-batch contract and must not be generalized to data
with interspersed padding.

The diagnostic performs additional GPU reductions, holds per-layer counters
until step end, synchronizes for bulk CPU transfer, and writes aggregate
JSONL. Its GPU memory, timing, compile interaction and I/O impact have **not**
been measured. Use a low sampling frequency and compare enabled/disabled
with matching source, work and instrumentation; do not treat sampled runtime
as an uninstrumented MFU result. Errors in a no-save diagnostic can abort an
attempt after an optimizer update, and cannot roll that update back. No GPU,
NCCL, WORLD16, privacy review, checkpoint, or recovery validation has been
performed for this implementation.

For a synthetic 49-layer/GA4/512-expert record with counters in 0–399, compact
JSON was approximately 1.12 MB **per rank per sampled step**. Actual size and
device/time overhead depend on assignments and have not been benchmarked.
