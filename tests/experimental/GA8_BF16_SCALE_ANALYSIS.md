# GA8 BF16 gradient comparison: scale position

The archived 48-layer, EP1/DP2 two-GPU proxy ran eight synthetic microbatches
per rank, with BF16 model computation and FP32 main-gradient storage. It first
backpropagated the native per-token **numerator**, reduced gradients, then
`finalize_model_grads` divided by the global supervised CE count. Its other
path independently computed CE, MTP and QSA sums and divided each by its own
global count before backward. Both used the same model, data, RNG resets and
`no_sync` schedule. FP32 output-level loss derivative checks matched, while
the expert-group gradient relative L2 versus the early-normalized reference
was 5.1664% and 5.1194% on ranks 0 and 1. The native same-path repeat was
identical. Those are recorded failures of the predeclared 5% diagnostic
threshold and remain failures; the experiment does not identify the more
accurate model gradient.

The relative L2 is `sqrt(sum((native-reference)^2)/sum(reference^2))` over
local shards in a parameter group. Most expert error energy was in nonzero
reference magnitudes between 1e-6 and 1e-4; it was not confined to nearly zero
reference values. From the probe's explicit masks, each rank had 632 CE tokens,
so this GA8 instance had a global CE denominator of 1264. Its gradient error
cannot be inferred from that number alone.

`tools/flash_next_bf16_scaling_probe.py` is a separate reproducible CPU toy,
not the model test. It uses 48 BF16 residual layers and eight synthetic
microbatches; per-microbatch parameter gradients are accumulated in FP32. Its
FP64 comparison keeps the *identical* quantized forward values but treats BF16
rounds as straight-through during the backward; it is an idealized backward,
not a high-precision run of the real model. With the fixed seed and CPU here,
all forward outputs matched exactly:

| Denominator | Early versus late relative L2 | Early versus FP64 STE | Late versus FP64 STE |
| ---: | ---: | ---: | ---: |
| 1024 | 0 | 0.5827% | 0.5827% |
| 1264 | 0.8659% | 0.6559% | 0.5827% |
| 2048 | 0 | 0.5827% | 0.5827% |

This demonstrates that moving a non-power-of-two division through BF16
backward can produce a measurable difference even with FP32 accumulation. It
does not establish the source of the real model's 5.1% discrepancy, compare
real expert/indexer/GDN kernels, or justify raising the tolerance. BF16 has a
wide exponent, but very small gradients and mixed auxiliary weights can still
underflow; conversely increasing an already unnormalized loss or gradient can
overflow or create nonfinite intermediates. Both must be measured per layer.

For an update define global counts `C` for CE, `M` for MTP and `Q_i` for each
of 13 QSA indexers. The intended objective is
`S_C/C + w_m S_M/M + (w_q/13) sum_i S_i/Q_i` (zero-count auxiliary terms are
zero). The native numerator is `S_C + w_m(C/M)S_M + (w_q/13)sum_i(C/Q_i)S_i`,
followed by a **single global** gradient division by `C`. Counts are staged
across ranks and all microbatches before backward. Replacing a denominator
with local counts, GA, or one shared CE count changes the objective.

A *diagnostic only* two-GPU matched-scaling probe is provided in
`tests/experimental/flash_next_ga8_matched_scaling.py`. It preserves the same
5% threshold and independent mask/math but multiplies its reference loss by
`C` before backward, then subjects both paths to the same final global divisor.
Compare that with the untouched archived early-normalized test; a matched
result checks objective/denominators at similar BF16 gradient scale, not
accuracy against FP64 and not equivalence to the original reference. It has
not yet run on GPUs, must use the original snapshot, fresh resource admission,
separate output and identical seed, and is not an authorization to launch.

The independently prepared worker-local snapshot is
`/tmp/flash-ga8-matched-snapshot-v4-1230`, with 266 manifest entries and
manifest SHA256 `1833b683504430cdea4c2a3081c8484ca2ab78c801b1ec711b8b1c4a9f4a7625`.
It is based on the 260-file archived source manifest; only `probe.py` differs,
and six pinned guard files are added. This version preserves all per-group
threshold statistics even when one rank fails, then uses a failure collective
before either rank can enter later coverage collectives. It never changes the
original tolerance. The archive's old `node.sh` is retained as source evidence
and must not be used as the launcher.

After the existing 16-GPU work and its descendants have exited, and after
checking no unrelated process owns either worker GPU or its cooperative locks,
the prepared launcher can be invoked on the worker with a new output directory,
unused local port, and the manifest SHA, for example:

```
bash /tmp/flash-ga8-matched-snapshot-v4-1230/guard/start.sh \
  /tmp/flash-ga8-matched-run-UNIQUE 39793 \
  1833b683504430cdea4c2a3081c8484ca2ab78c801b1ec711b8b1c4a9f4a7625
```

The launcher takes the old combined lock and the two per-GPU cooperative
locks, checks pinned source and runtime identities, starts an independent
cgroup monitor, and checks device idleness twice before the two ranks start.
Rank stdout/stderr, source pre/postflight, sampled GPU/cgroup status, threshold
diagnostics, exit codes and cleanup are written under the new output. The
guard returns zero only for both rank exits zero, no guard incident, an empty
reaped tree and a live observer through cleanup. A complete test pass also
requires inspecting both `ga8-rank*.json` reports, their counts, coverage and
threshold results. The separate read-only auditor prepared on the worker is
`/tmp/flash-ga8-matched-audit-v4-1230.py` (SHA256
`cb77037a5ad80c1a92e16483433310daab6eb4d9196536127e89903b0c61f5a6`):

```
/usr/bin/python3 /tmp/flash-ga8-matched-audit-v4-1230.py /tmp/flash-ga8-matched-run-UNIQUE
```

The auditor refuses missing rank reports, a nonzero guard result, changed
manifest/runtime identity, bad counts/coverage, threshold failures, incomplete
cleanup or a drain timeout. Failed/absent reports and aborted cleanup are not
success. The
polling-timeout test uses a killable sleeping process, not a real D-state; an
unreaped kernel task leaves cleanup incomplete and retains locks/monitoring.
GPU locks are cooperative and GPU polling does not reserve devices against
uncooperative tasks. The historical run used `torchrun` while this guard starts
direct ranks, and the prior run did not record every package/build identity;
these are additional limitations when interpreting the comparison.

Potential precision work requires new measurements rather than a changed
threshold: (1) capture actual per-layer BF16 inputs, upstream gradients and
expert routing under both paths; (2) compare selected backward kernels and
layer slices against an FP64 or FP32 oracle on the same quantized forward and
fixed routing, including zero/underflow/overflow and CE/MTP/QSA terms; and
(3) test selective FP32 accumulation/intermediate gradients where supported,
measuring memory and actual MFU. FP32 FSDP *main-gradient storage* by itself
does not make all preceding BF16 backward intermediates FP32. A power-of-two
loss scale may protect dynamic range but does not remove ordinary BF16
rounding and cannot be claimed to improve this error without an experiment.
Any such change needs an exact inverse scale applied once after collective
aggregation and before clipping/optimizer update, plus finite/skip and empty
count tests, so that all three objective denominators remain unchanged.

## a01 stop and forensic guard revision

The first v4 attempt started after b07 exited and the two GPUs and locks were
idle. During initialization the GPU observer saw more than one distinct NVML
compute PID on a target GPU, sent TERM and returned rank codes `[-15,-15]`.
The observer had not saved the anomalous raw PID list, so that record cannot
prove whether those PIDs were the two training ranks or an unrelated workload.
Both ranks produced no gradient result. The guard proved an empty reaped tree;
its source postflight passed. Its own exit was 1. Complete logs were preserved
under `/tmp/flash-ga8-matched-run-a01-final` and cross-checked against worker.

The v5 guard preserves the same hard rule that more than one observed compute
PID per target GPU aborts. It additionally stops if a target GPU's first
observed runtime PID later changes, even if only one PID is present at a time.
It fsyncs each raw NVML GPU inventory and PID/UUID/memory list, local rank
PID/starttime/NSpid/namespace, and the error record before signaling. These
records do not prove PID ownership: the worker's namespace and NVML PID domain
have not been reliably mapped. Locks remain cooperative. Preflight must see
idle GPUs; an extra or changing unknown PID during runtime remains fatal.

The v5 worker bundle is `/tmp/flash-ga8-matched-snapshot-v5-1230`, source
manifest SHA256 `953ed1acf10cf094c391ce0c1aacb720bce76aae8bed717581f3fdf1ae30c5cb`.
The v5 standalone auditor is `/tmp/flash-ga8-matched-audit-v5-1230.py`, SHA256
`682ebde3b04f9a39859bf034b85c205398bebf723446af3acd452cc9897d961f`.
A GPU attempt still requires a fresh unique output/port, separate proof that
both devices and locks are idle, and coordination with all full-node runs.
The v4 run and failure remain historical; no accuracy or MFU claim follows
from either the failure or this observer change.

## v5 a02/a03 attempts

The v5 a02 attempt timed out after 45 seconds while importing the pinned Python
runtime over shared storage. No rank started; the preflight subprocess exited,
the guard returned 1, and all device locks were released. During the wait its
wchan was `rpc_wait_bit_killable`; a subsequent pair of bounded CPU imports on
the two nodes completed in 3.25 and 5.96 seconds. This event did not execute
or numerically test the model.

The authorized a03 retry started after five recorded idle observations. It
captured an initial GPU0 NVML compute PID 755506 using 708 MiB, followed by
snapshots with no compute applications; roughly 62 seconds after that first
observation, GPU0/1 instead showed NVML PIDs 751533/751534. Both rank processes
were still alive with the same local PIDs and starttimes. The guard recorded
all raw PID/UUID snapshots and aborted because GPU0's observed PID changed;
rank exits were -15/-15 and guard exit was 1. It reaped the tree, retained
source-postflight evidence and released all device locks. Both rank result
files are absent, and the independent auditor reports INCOMPLETE. Since the
NVML and local PID namespaces cannot presently be mapped, these records do
not prove which process owned the earlier or later GPU contexts. No new GA8
numerical result or MFU is available.

Both attempts, their launch logs, and the five pre-attempt samples were copied
to `/tmp/flash-ga8-matched-run-a02-a03-final`; every file was checked against
its worker SHA256. The forensic monitor and v5 bundle remain diagnostic-only.
