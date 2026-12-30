# Grouped-expert descriptor prototype

This CPU-only prototype is not connected to fresh replay or training. It
adapts the pinned grouped-export order to the existing experimental
node-broadcast validator without reordering conversion calls. The input
includes an independently supplied set of grouped HF source keys, full BF16
`[experts,rows,width]` source metadata, and the **observed** sequence of
`(source key, local expert)` export results. For EP8 and 512 experts, each
result expands to `local + i*64` for `i=0..7`, matching the existing verifier.
EP size is explicit and every source's expert count must be divisible by it.

Each `(HF key, expert index)` becomes one virtual BF16 `[rows,width]` object.
Its JSON-encoded identity is injective, with an explicit lookup back to the
parent key and expert index; it is not a new HF source key. The prototype
preserves the input order, chunks rows under the existing block limit, requires
every independent source key, and uses the original `_validate_plan` to
require a complete, gap-free, non-overlapping byte interval for every virtual
expert. Missing or repeated local expert exports are rejected. Source metadata
and task inventory must be independently derived from the real verifier: a
candidate-supplied incomplete inventory is not proof of completeness.

Run the local, single-process tests with:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  python tests/unit/test_flash_replay_expert_descriptors.py -v
```

Tests cover a 512-expert/EP8 descriptor-only sequence, multiple interleaved
source tensors, missing/duplicate/out-of-range exports, dtype/shape/size and
source-inventory errors, and corrupted or missing byte intervals. A tiny
temporary safetensors file is compared to the exact `_compare_expert` and
`_same_bytes` functions extracted from the checked-in verifier, including one
corrupted rank-local expert. The fixture runs from local `/tmp` and contains no
real model weights. It does not execute the actual Bridge, EP8 communication,
real 16-rank export order, node-broadcast collectives, source proof or full
fresh replay. PLE owner validation remains unchanged and out of scope.

The separate CPU transport integration test runs four local Gloo processes,
simulates two nodes and eight virtual EP owners, and routes the generated
interleaved expert descriptors through `verify_window8`:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp \
  python tests/unit/test_flash_replay_expert_broadcast.py -v
```

Its two sources contain 16 experts each, split into 80 blocks and ten windows.
The four synthetic processes have different expert ownership and local
enumeration orders, but agree on the supplied export sequence and plan; each
independently compares all 32 virtual experts, including experts assigned to a
different process. The toy's synthetic gather reconstructs complete exported
weights on every rank; it is **not** a real EP8 or Bridge collective. The
leaders read 1,344 logical bytes in aggregate, and the four ranks compare
2,688 bytes. Tests reject missing/duplicated synthetic ownership, a rank-local
missing or corrupted expert, a source read failure, a missing descriptor and
different node references even when both local ranks match the wrong reference.
All four ranks observe the same failure; no GPU or real source is opened.
This only demonstrates ownership independence **given an already agreed
export order**; the real Bridge's rank-by-rank order still requires validation.

Before a real two-node audit, actual rank-by-rank Bridge task/export order must
be captured without changing its collectives; the caller must prove agreement
and map actual data and source descriptors for every rank. Source payload and
proof integrity, exact full source/PLE coverage, DCP shard hashes, bounded
memory, cross-node Gloo failure/timeout cleanup and an independent audit of any
changed replay algorithm remain mandatory. A node digest agreement or a leader
comparison does not replace per-rank byte comparison or an external source
binding. No measured NFS or throughput result is implied.
