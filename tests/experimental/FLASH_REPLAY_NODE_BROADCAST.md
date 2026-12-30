# Node-local reference-block broadcast: synthetic CPU prototype

Status: **not wired into training, not a proof and not a performance result**.
`tools/experimental/flash_replay_node_broadcast.py` is exercised only with
synthetic in-memory data by `tests/experimental/flash_replay_node_broadcast_gloo.py`.
It does not open real weights or use CUDA. Every rank receives the same
reference bytes for a covered tensor and independently compares those bytes,
the tensor dtype and the complete tensor shape against that rank's own actual
weight. No leader comparison result substitutes for any other rank's check.

The caller supplies an ordered list of byte-block descriptors and the expected
full tensor inventory. Every rank collectively agrees on both, the exact
node-group partition and its leader before reading. The prototype rejects
missing/extra/duplicate tensors, gaps, overlaps, out-of-order byte ranges,
shape/dtype/size inconsistency, incompatible rank plans and any PLE descriptor.
It accepts only BF16/I64 dense or expert tensor metadata and caps each
reference broadcast block at 16 MiB. A block-size cap is not a total RSS cap:
this simple Gloo prototype also materializes reference bytes, a broadcast
tensor, actual bytes and a comparison tensor. Conversion/export buffers,
allocator overhead, copies, metadata and file-cache pressure are additional.

For every block the node leader catches a reference-read exception, broadcasts
its status to its node, then all ranks make the same WORLD Gloo failure
decision. On success it broadcasts reference bytes inside the node and all
ranks agree on a SHA-256 digest of the payload. This catches different node
references, including one matching all local corrupted weights; agreement is
not an external proof that the source itself is correct. Each rank then
compares its own actual tensor slice and participates in another WORLD
failure decision. A caught read, size, dtype or comparison error makes all
ranks fail before the next block. An abruptly dead peer or collective-level
failure is not converted into a clean Python protocol failure: finite
process-group timeouts and an external identity-checked process-tree guard
must terminate the attempt. Never retry silently or resume partway through.
The current prototype uses two WORLD reductions, one WORLD digest agreement,
and two node broadcasts per
block; that overhead could dominate and is not hidden or benchmarked.

The relevant production path is `fresh_replay.replay_verified_fresh_init` →
`checkpoint_verify.verify_restored_weights`, with direct embedding/head
`_compare_tensor`, grouped-expert `_compare_expert` and other native reverse
mappings. Their actual per-rank conversion order and emitted descriptors must
first be shown identical for a shared broadcast plan, including EP8/EDP2,
MTP and the pinned Bridge's own collectives. The synthetic all-rank-identical
plan deliberately rejects nonidentical plans rather than trying to reorder
production collectives. A real deployment would need consistently created
node-local Gloo groups and a WORLD Gloo control group on every rank even if
training's default group is NCCL. Group creation, ordering, backpressure,
NFS-source failures, thread affinity, CPU/host RAM, I/O/PSI and cgroup limits
must be independently validated. PLE is different: each rank validates its
own disjoint WORLD owner range, so the existing PLE read/compare stays intact;
sharing those nonidentical owner slices would need a separate audited design.

An optimistic logical-byte illustration for two 8-rank nodes is non-PLE
`16 × 257.6 GB` reduced to `2 × 257.6 GB`, plus unchanged PLE `102.4 GB`:
about 4,224 → 617.6 GB, or 85% less *logical source reads*. The checkpoint
shard hashes, DCP loading and other I/O are not included or reduced. OS page
cache, mmap readahead, NFS server caching, group communication, copying and
CPU comparison mean this is neither measured physical NFS traffic nor a
startup-time prediction. Benchmark one exact same-source WORLD16 workload,
record per-node NFS counters, cgroup memory/PSI and total wall time, and compare
all rank/key/slice inventories, not just an aggregate throughput number.

The current proof binds `checkpoint_verify.py`, `fresh_replay.py`,
`streamed_bridge.py`, `ple_reader.py` and related source to an independent
prior audit; its HF inventory digest is not a SHA of every model payload.
Any integration that changes replay ordering, reader or comparison code is a
new algorithm and needs a new independent source/payload/transport audit and
proof chain. Do not modify or bypass `_validate_replay_algorithm_binding`,
weaken full-source or owner coverage, substitute a leader's success for rank
checks, or train with this prototype.

Run the CPU-only regression with `CUDA_VISIBLE_DEVICES=''` and one CPU thread:
`python -m pytest -q tests/unit/test_flash_replay_node_broadcast.py`. WORLD4
uses two synthetic two-rank nodes and three small blocks. On success it
observes **1,616 logical bytes** for the four-rank baseline versus **808 bytes**
read by the two leaders, and **1,616 bytes** independently compared across
all ranks; the maximum per-block limit in that test is 512 bytes. It injects
one distinct rank corruption at a time, a rank comparison exception, either
leader read failure, malformed reference length/dtype, actual dtype mismatch,
plan/inventory mismatch, missing coverage, oversize, PLE, leader mismatch and
a divergent node source with matching corrupted local weights.
A separate subprocess kills one peer and requires a nonzero torchrun outcome;
that exercise is local and does not prove real cluster cleanup or performance.
