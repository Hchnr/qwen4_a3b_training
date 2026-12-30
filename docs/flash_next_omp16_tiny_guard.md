# Guarded OMP8/16 tiny optimizer contract

This is a two-GPU, 48-layer tiny Flash-Next MFSDP-v2 diagnostic, not a
throughput or MFU measurement. Each of three steps computes one shared
forward/backward, then replays the same gradient into independent OMP8 and
OMP16 CPU AdamW optimizers. It compares clipped gradients, BF16 weights, FP32
master/m/v/step and actual thread events bitwise. The fused AdamW configuration
is required. This does not independently compare OMP8 vs OMP16 forward or
backward trajectories, exercise GA4 accumulation, or use WORLD16/EP8.

The isolated worker snapshot is `/tmp/flash-omp16-mfsdp2-tiny-snapshot-1230`;
it contains the 278-entry OMP16 training manifest unchanged, the 8-vs-16 tiny
probe and six guard files. The 285-entry manifest SHA256 is
`c43aa5dff3f556b5f72b1ebfc5a62d800f3b745a272e9b168fa95084eda93021`.
Snapshot, worker Megatron revision, two critical file hashes and model config
have been checked without touching GPUs. A separate Action58 data/count gate
also passed, but this tiny probe uses synthetic data and that gate is not a
gradient or training authorization.

The guard takes worker GPU2/3 cooperative locks, checks pinned sources and
runtime, starts an independent memory observer, and checks both GPUs idle twice
before launch. Polling is bounded; a child stuck in uninterruptible kernel
sleep cannot be killed, so the subreaper keeps locks and monitoring until it
can prove cleanup. The bounded-query test simulates a killable child, not a
real D-state. No GPU test has yet been run. Five CPU-only Gloo guard scenarios
(normal, rank failure, memory abort, TERM, monitor death), 13 source/thread
unit tests with 9 subtests, and 5 result-audit tests passed.

Run only after the existing 16-GPU job and the GA8 tiny test have exited, the
parent has explicitly allocated the resources, both GPUs and relevant locks
are idle, and a fresh unique port and output directory are chosen. For example:

```
bash /tmp/flash-omp16-mfsdp2-tiny-snapshot-1230/guard/start.sh \
  /tmp/flash-omp16-mfsdp2-tiny-run-UNIQUE 39794 \
  c43aa5dff3f556b5f72b1ebfc5a62d800f3b745a272e9b168fa95084eda93021
```

After authoritative guard exit and complete cleanup, validate both rank
reports and monitor outcomes with the independent worker-side auditor
`/tmp/flash-omp16-mfsdp2-tiny-audit-1230.py` (SHA256
`54c48f8398a507f327e4882c29697f6c4d311bce3b870fbda235a3de5f85efe1`):

```
/usr/bin/python3 /tmp/flash-omp16-mfsdp2-tiny-audit-1230.py \
  /tmp/flash-omp16-mfsdp2-tiny-run-UNIQUE
```

The auditor requires normal exits, no incidents or late cleanup, pinned
source/runtime, two reports, three steps, requested/actual 8/16 events, fused
mode, finite loss/norm, nonzero gradient shards, unchanged frozen table and
matching optimizer outputs. It cannot establish GPU hardware utilization,
real training numerical equivalence or performance. Locks and sampled GPU
ownership cannot exclude uncooperative workloads. The historical 2/8 tiny
run used `torchrun`; this guard starts the two ranks directly, an additional
source of potential differences to consider.
