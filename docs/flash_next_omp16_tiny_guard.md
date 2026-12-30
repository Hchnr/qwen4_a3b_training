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

## Forensic v2 candidate

The v2 worker-local bundle `/tmp/flash-omp16-mfsdp2-tiny-snapshot-v2-1230`
has 285 manifest entries and SHA256
`6a80d2d38112c6e2a49e340c5872e1ada8f2c3d0192a98c444f59fadf692fd4a`.
The probe and 278-entry training source remain unchanged. It adds fsynced raw
NVML PID/UUID/memory records, local rank PID/starttime/NSpid/namespace and the
error before an observer-triggered abort. The existing rule aborting on more
than one target-GPU app remains; an observed PID change on the same GPU also
aborts. First-seen PID identity is explicitly unverified, not a proof of
ownership or an NVML-to-container namespace mapping. The guard still requires
two idle preflight snapshots and cooperative GPU2/3 locks.

CPU-only fault tests passed all five guard scenarios; 24 unit tests and 9
subtests covered the source gate, CPU thread configuration, bounded queries,
PID evidence and result auditor. These tests do not prove behavior for an actual
D-state child or a full GPU/NCCL run. Worker source and runtime identity passed
read-only verification. Run only with allocated resources, a fresh output and
port, after the active full-node experiments and the GA8 test are finished:

```
bash /tmp/flash-omp16-mfsdp2-tiny-snapshot-v2-1230/guard/start.sh \
  /tmp/flash-omp16-mfsdp2-tiny-run-UNIQUE 39794 \
  6a80d2d38112c6e2a49e340c5872e1ada8f2c3d0192a98c444f59fadf692fd4a
```

After exit, audit with the separate worker script
`/tmp/flash-omp16-mfsdp2-tiny-audit-v2-1230.py` (SHA256
`f7499a612512056384359a4d6558a5e66c8754f9a312c269a542a9df266b9906`).
The auditor reports the namespace-mapping status separately; an unknown
mapping is not proof of GPU ownership. It does not convert the tiny optimizer
contract into GA4, full-model, WORLD16, or MFU evidence.

## 2026-12-30: first guarded v2 GPU result

Worker GPU2/3 diagnostic `flash-omp16-mfsdp2-tiny-run-a01-1230` completed
three optimizer updates. Guard exit was 0; both rank exits were 0; the
observer remained alive through cleanup; the reaped tree was empty; there were
no guard incidents, rescued processes or timeout. The independent result audit
returned PASS. All files were copied to
`/tmp/flash-omp16-mfsdp2-tiny-run-a01-final` and checked by SHA256 against the
worker originals.

| Rank | Gradient shards checked per update | Actual events per update | Result |
| ---: | ---: | --- | --- |
| 0 | 682 | `(requested, actual)` = `(8,8)`, `(16,16)` | 3/3 matched |
| 1 | 1849 | `(requested, actual)` = `(8,8)`, `(16,16)` | 3/3 matched |

The clipped gradients, BF16 parameters and FP32 master/m/v/step were bitwise
equal between the two optimizer calls on all three updates. Fused AdamW was
recorded. Sampled total GPU memory peaks were 10,601 MiB on each target card;
PyTorch's max allocated value was 724,201,472 bytes per rank. The sampler saw
other applications on GPU4/5 during the run, but no extra target-GPU compute
application or PID change; NVML-to-container PID mapping remains unproven.
Both target GPUs and device locks were free after exit.

This is the same-gradient, EP1/DP2 tiny optimizer contract only. Its one
forward/backward per update is reused for both optimizers; it does not
establish independent OMP8/16 forward or backward equivalence, GA4 loss
normalization, WORLD16/EP8 behavior, full-size correctness or any MFU gain.
