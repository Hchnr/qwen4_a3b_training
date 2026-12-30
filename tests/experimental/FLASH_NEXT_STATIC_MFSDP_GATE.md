# Synthetic 2K static-Inductor / MFSDP2 gate

This is a new, opt-in test-only probe. It does not edit the active trainer or
enable compile in a recipe. The actual source base is the 2K QSA tiny branch;
its `compile_model` function matches the 47ad5ff compile implementation, but
this is **not** the 47ad5ff 4K CE64 recipe. The 2K experiment explicitly
rejects CE64, QSA precast, shared teacher and FP8 alternatives.

Run four fresh A1/A2/B1/B2 processes with the same pinned source, random model,
input tensors, loss mask, vision, packed lengths and BF16 environment. All
arms use the same `megatron_compiler_boundaries(qwen4=False)` context; B only
calls `compile_model([model], dynamic=False, vision=False)` before the real
Float16Module/Megatron MFSDP2 wrapper. The compile call uses Inductor,
`fullgraph=False`, disabled CUDA graphs and emulated precision casts. Both
ranks must have finite full loss/gradients and the established observer must
see 13 QSA layers and their 13 checkpoint replays on the actual native dense
sentinel. MTP and vision use the same tiny synthetic input as the prior
integrated QSA experiment, with a frozen CPU Engram owner.

The initial a01 probe used these conditions and its B1 failed during MoE
metadata `record_stream` tracing. The subsequent candidate adds a test-only,
default-off boundary around the alias `token_dispatcher.maybe_move_tensor_to_cpu`
in **all** four arms. It calls the unchanged original function with the same
arguments from the original side-stream context. Do not assume it fixes other
graph breaks; the a01 failure remains recorded.

Before the new four-arm run, build the same commit with `--kind stream` and
run its separate two-rank guard. It compares the original and disabled-alias
helpers on real CUDA side streams for all combinations of `as_numpy` and
`record_stream`, verifies the side stream and original arguments, waits for
the copy event and compares the result. The source remains alive until the
event, so this is **not** a proof of all asynchronous allocator lifetimes.
Any failure stops the model run. The model bundle uses `--kind model`.

The existing four-arm comparator is unchanged. A/A and B/B must be bitwise
repeatable, and every A/B loss and recorded gradient tensor must be bitwise
equal, with all input/weight/backend/QSA metadata matching. Both candidate
ranks must report the compile wrapper installed and at least one process-wide
Dynamo graph. Zero graphs, any failed rank/guard, mismatched mode, missing
gradient or bitwise failure is a **FAIL**; do not use the exploratory threshold
to replace this gate. Guard ECHILD is required. The comparator also reports its
separately preregistered exploratory error statistics; those cannot turn a
strict failure into a pass.

Dynamo counters are process-wide: nonzero graphs do not by themselves prove
that the intended language forward was captured rather than another function.
The QSA metadata observer uses Python hooks and may itself create graph breaks;
if it changes compilation behavior the result is an instrumented diagnostic.
Record each rank's graph-break reasons/counts and allocator peak; the first and
only forward includes cold compilation. No repeated in-process pass is done,
so graph reuse and shape/metadata recompilation are **not tested**. This is a
single synthetic 2K update without optimizer or checkpoint and has EP1/DP2,
not EP8/EDP2. Do not report time, speedup, FLOPs or MFU from these arms.

Build a new bundle only from a committed immutable revision and a guard whose
six files match the previously audited guard hashes:

```sh
python tools/prepare_static_compile_probe.py --repo "$PWD" \
  --guard-reference /tmp/qsa-precast-integrated-bundle-1230/guard \
  --output /tmp/UNIQUE_BUNDLE --commit FULL_COMMIT_ID
```

The output must be copied or built on the master node, where its pinned
Megatron checkout, CUDA software and the pinned venv are present. Record the
manifest SHA from the builder; never substitute an existing output directory.
After confirming both nodes have no active 16-GPU experiment, and target
devices 2/3 plus all cooperative locks are free, launch exactly once:

```sh
setsid bash /tmp/UNIQUE_BUNDLE/runner.sh /tmp/UNIQUE_BUNDLE \
  /tmp/UNIQUE_RESULT MANIFEST_SHA256
```

The outer runner holds per-device and paired cooperative locks; the guard
atomically holds the selective locks, checks target NVML state before each arm,
pins sources, supervises both ranks and retains locks through ECHILD. Locks
are cooperative and cannot protect against an uncooperative process; NVML PID
ownership is not proven across namespaces. Any failing arm stops the sequence,
preserves logs and is not retried without diagnosis. A CPU test cannot prove
the complete CUDA/FSDP/optimizer/memory contract. Successful tiny results are
only a prerequisite to independently validating the full data, distributed
numerical quality, peak memory, recovery and 16-GPU effective MFU.
