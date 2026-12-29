# Native 4K diagnostic preparation

Status: CPU unit-tested configuration and audit tooling only. No 4K real data,
proof preflight, GPU, numerical gradient equivalence or throughput has been tested.
The prior 2K GA audit does not validate this changed 4K workload. Do not begin
while another training run uses the two nodes.

`resolved.py` checks all resolved settings relative to the measured 2K GA4 run.
Native fixed Action58, BF16, fixed 4096 padding, packing, full samples and frozen
Engram are retained. GA1 tests GBS16 and GA2 tests GBS32; neither has the same
update trajectory as GA4. The project builder explicitly re-enables gradients for the QSA indexers and
checks that only Engram is frozen. The existing rank0 parameter audit records
39 trainable indexer parameters and a single frozen Engram table; it does not
by itself prove that each indexer parameter received a nonzero KL update.

Run `run_cpu_audit_node.sh` concurrently on both nodes, separately for the 2K GA4
and the 4K GA1 configurations, choosing unique ports and output directories.
Set `FLASH_NATIVE4K_PYTHON` and `FLASH_MEGATRON_CHECKOUT` to the pinned runtime
and checkout. The script hides GPUs, uses 16 CPU/Gloo ranks and preserves per-rank
JSONL including complete failure traceback; it reads actual data so run only
when resources and I/O are available. Collect both nodes' rank00–15 files into
separate base and candidate directories, then run `compare_audits.py --base ...
--candidate ...`. It validates individual sample identity, input/label/mask and
pixels/grid, segment boundaries and CE/MTP/QSA counts. It compares the common
per-rank sample prefix; it does not prove complete data coverage, gradient
identity, training performance or model correctness.

Run `proof_check.py --config ... --init ... --proof ... --ga 1` on each node
with the pinned environment after the current run ends. It checks source import
proof and no-save recipe, separately from the new data audit. A successful
import proof alone does not validate 4K data. Rebuild source manifests, perform
fresh resource/peer admissions and verify the 4K data before a GPU run. Existing
measured GA4 `train_node.sh` rejects 4K config; its GA2 gate is tied to the old
2K audit. Do not reuse that gate as 4K evidence or bypass it. Prepare a new guarded
4K launcher and evidence bundle before running.

The QSA indexer shape-only bypass applies up to 2051 physical positions for
budget 2048 and compression 4. A 4096 physical pack exercises the hard-selection indexer path even
if real segments are short; the 2K shortcut also retains the differentiable KL
indexer projection. Thus 2K runtime QSA and estimated FLOPs cannot establish
4K behavior. Record the actual backend and optimizer, host memory, all GPU memory
and allocation retries. 4K has not been shown to fit; 2K rank0 recorded peak
61,315 MiB allocated and 78,296 MiB reserved out of 81,559 MiB. Reserved includes
reusable cache, so it cannot prove either success or OOM. GA2 stages twice as many
4K CPU microbatches per update as GA1; verify both host pressure and data bounds.
Never substitute physical throughput or simulated packing for measured effective
MFU. Sequence budget errors abort with identity and full exception chain: never
truncate, replace with synthetic long contexts, or silently discard failures.

## Packed QSA prototype

The isolated source branch contains a packed shortcut for main-attention hard
selection only. It is disabled by default. The separate
`flash_next_16gpu_native4k_ga1_shortcut_diagnostic.toml` explicitly enables it;
the enabled setting is included in the run fingerprint and strict snapshot. `_packed_lengths` first validates every query/key offset and
binds their tensor identity and mutation versions. If all physical segments,
including padding, satisfy `floor(length / compress_ratio) <= block_topk`,
with force-sparse disabled, attention can use the all-blocks dense sentinel.
Ordinary in-place mutation or replacement of offsets, an oversized segment or
forced sparse mode retain the original selection path. This assumes offsets are
project-owned and immutable after validation: version counters cannot detect
`.data` writes or modification through external/raw pointers, so the check is
not a security or arbitrary-untrusted-tensor boundary. The separate differentiable KL indexer and loss
always run; no claims about 4K speed or GPU equivalence have been made.

Toy CPU tests compare Megatron-native masked attention with the candidate main
forward and gradients, plus KL/indexer gradients; they include the boundary,
padding and fallback cases. Production readiness requires actual multi-rank
4K BF16 forward/backward and optimizer-update equivalence, QSA/backend tracing,
real data audit, resource admission, and measured effective throughput.
