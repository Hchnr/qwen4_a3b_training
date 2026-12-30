# QSA teacher rounding probe

The earlier 2K BF16 synthetic MFSDP A/B comparison failed the strict bitwise
gate: rank 0's third QSA sum changed, and rank 1's trunk layer 31 and MTP
indexer gradients changed. The sole candidate change computes teacher QK with
one shared K prefix and then gathers logits, instead of gathering K per query
and applying the original QK contraction. Different GEMM shapes/accumulation
can change floating-point rounding, but previous logs did not capture the
intermediate tensors; they do not prove the first divergent operation.

This test-only diagnostic repeats one baseline and one shared-teacher arm
with the same synthetic 2K/EP1-DP2 MFSDP tiny setup and takes detached CPU
snapshots of the initial-forward QSA inputs for rank 0 trunk layer 11 and rank
1 trunk layer 31 and MTP. The snapshot copies synchronize and may perturb
scheduling; neither timing nor equivalence to an uninstrumented run is assumed.
No real data or model is captured. Each snapshot is rank-local, SHA-bound and
the two arms' Q/K inputs, teacher tensors, shape and metadata must be bitwise
identical before a causal comparison is reported.

Offline replay uses captured inputs to reproduce original, shared and an
independent test-only pre-cast variant. It records A/A, B/B and P/P bitwise
repeats, loss and Q/K gradient differences, original-versus-shared logits,
masked valid logits and KL teacher targets per chunk. The first differing
valid dot product is compared with a direct FP64 product/sum on the same BF16
operands; this small reference is not a bound on downstream KL or gradients.
Where available, replayed baseline/shared QSA losses are compared bitwise with
the previously observed uninstrumented tiny runs. Any input mismatch,
nondeterministic repeat or mismatch against prior results limits attribution.

The pre-cast alternative is copied into the test harness only from the prior
`hcr/flash-next-qsa-teacher-precast-1230@bacabf0` work. It retains the original
gather and `einsum` contraction and moves BF16→FP32 casts before repeated
indexing. It trades memory and data movement for fewer repeated casts; it does
not eliminate gathered K, and it is not assumed faster. Do not enable it in
production or change either the previous strict gate or exploratory criteria.
Any performance test must be separately labeled and cannot count as MFU.
The offline tool's optional pre-cast microbenchmark runs only if strict
baseline/pre-cast equality, within-arm repeats and (when supplied) original
baseline-loss reproduction pass. It stages captured synthetic tensors on the
device, alternates the two paths after warmup, and reports synchronized wall
time, CUDA event span and allocator peak. It is neither whole-model timing nor
evidence that the previously failed shared-K gate passed.

## CPU synthetic check, 2026-12-30

With seed 99777, BF16 tensors, T=2048, segments 701/545/802, valid lengths
701/545/0, 8 Q heads, 2 KV heads, head width 32 and query chunk 64, the
single-thread CPU analysis examined 20 chunks. Baseline, shared and pre-cast
each repeated bitwise; their loss was 609.9677124023438 and their Q/K gradients were bitwise identical,
as were all valid teacher logits and targets. This was a newly generated
synthetic input on CPU, **not** the prior GPU tiny's captured tensors; it does
not reproduce or explain the GPU divergence, prove GPU correctness, or provide
performance data. The controlled GPU capture and replay remain pending while
the target devices are occupied.

## Captured GPU replay, 2026-12-30

A1/B1 on master 2/3 completed with per-rank exits 0 and guard ECHILD.
All captured A/B inputs matched bitwise and replay reproduced both original
uninstrumented A/B QSA losses exactly at all three targets, under TF32 on.
At rank 0 trunk11, rank 1 trunk31, rank 1 MTP, valid teacher logits differ
by at most 1.907e-6, 3.815e-6, 2.861e-6 and target probabilities by at most
2.235e-8, 2.980e-8, 2.980e-8. The first valid differing element in each
sample matches a direct FP64 dot for baseline, while shared differs by an
ULP-scale amount. This is a sample, not an accuracy bound. The trunk11 KL
shift is reproduced (6.103515625e-5). Isolated index Q/K gradients matched
bitwise at all three targets; the earlier complete-model projection gradient
differences remain unexplained. Original shared-K strict gate still fails.

The pre-cast variant matched loss and input gradients bitwise in these three
isolated replays, with within-arm repeats exact. Ten staged synthetic-input
single-GPU trials give baseline/precast medians in ms of 22.357/22.045,
22.161/21.660, and 21.920/21.537, respectively; peak allocated 99,055,616 /
97,926,656 bytes for the first two and 98,980,352 / 97,926,656 bytes for MTP.
These short captured-input microbenchmarks are not training throughput or MFU.
Replay logs, captures, source and guard results are archived as
`outputs/flash-next.bbCEKuZ4/runs/qsa-rounding-capture-a01-20261230.tar.gz`
SHA256 `bd9afc2c4c77c8e87eef963856e64f80a2ff9152c004a1684e95be9be2919169`.
Original full gradients remain node-local and their hashes are in the archive.

## Preregistered independent precast full-tiny gate

Run four fresh isolated processes A1/A2/B1/B2 with original capture probe,
unchanged synthetic BF16 2048 multi-document MFSDP2 EP1 tiny, native dense
sentinel and MTP checks. The only A/B change is selecting the test-only
precast teacher function with `precast_teacher=False/True`; source, full model,
weights, input hashes, geometry, dtype, TF32 settings, and environment must
match. A/A and B/B loss/gradient dictionaries must match bitwise and A1/B1
loss and every gradient tensor must match bitwise with all recorded invariants
matching, using existing `flash_qsa_teacher_compare_2k.py` without weakening.
Both ranks and guards must exit normally. Preserve failed gates and don't
integrate the candidate. Only if the full-tiny strict gate passes may a further
precast microbenchmark be run; it cannot establish end-to-end MFU or certify
full-scale 16-rank training. The past shared-K gate remains failed regardless.

## Precast full-tiny result

Four independent arms completed normally at 2026-12-30 08:56–09:00 UTC;
all rank exits were 0, all guard incidents empty and all guard process trees
were empty/ECHILD. Baseline A/A, precast B/B, and baseline/precast A/B each
passed the unchanged strict bitwise loss/gradient gate and all invariants.
Ranks 0 and 1 each reported 2514 gradient tensors (1832 and 665 empty shards
respectively); no nonfinite or differing gradient values occurred. TF32 was
on. This is 2K synthetic BF16 Megatron MFSDP tiny with EP1/DP2, random model
and data, no optimizer update, no 16-rank/real-data certification or MFU.
The earlier shared-K failure remains intact. Source commit `6d2032a`, bundle
manifest SHA256 `80a8eefe944943d29de27564c965e391aacec75ea4433f8fc8adcb76a0f4f77e`,
probe SHA256 `80b83729608e84943f78ecef56d9c1c9f3a54bd4ee99307992c88bd7f543ffef`.
Archive: `outputs/flash-next.bbCEKuZ4/runs/qsa-precast-fulltiny-a01-20261230.tar.gz`
SHA256 `2034f01080d1b690662b5a1940c9a92665ca176bf83c0947fe959b4c55f84143`.
Full gradient files remain node-local; their hashes are in the archive.

## Default-off integration candidate

An isolated branch proposes `QWEN_FLASH_QSA_PRECAST_TEACHER=1`, fixed on first
read and defaulting to off. The run snapshot records an explicitly provided
setting; pre-wrap WORLD agreement rejects mismatched rank modes. The switch is
allowed by the main launcher only for an implicit-dense node-local no-save
diagnostic. Only the exact native implicit-dense sentinel is eligible; all
other selections follow the original path. Detached teacher Q/K are converted
lazily, once per call, and never cached across calls. This is a candidate, not
an approval to change active training.

The preceding real two-rank test used test-only injection, not this integrated
entrypoint. Before even a full-model diagnostic, run identical-input A/A/B/B
through the integrated entrypoint with the same original bitwise criteria,
verify distributed agreement and native dense/non-dense routing, then run a
real-data EP8/WORLD16 diagnostic with the proper GPU and host-memory budget,
TE backend, data, MTP, checkpoint replay, optimizer update, and explicit
memory/grad/numerical audit. Independently measure a clean steady-step window
and calculate effective MFU from the original accounting; the tiny result and
isolated GPU timings establish neither full-scale correctness nor MFU gain.

## Preregistered integrated entrypoint gate

Run four fresh processes with identical weights, data and config through the
actual modified `qsa_native` and `qsa_loss`; the sole configuration difference
is A: precast=0 versus B: precast=1. No injection or monkeypatch of QSA loss is
allowed; the observation hook remains read-only. Both ranks must confirm the
requested mode and native dense sentinel, all source and input hashes must
match, A/A and B/B must be strictly bitwise repeatable, and all rank-local
losses and gradients must be strictly bitwise A/B equal using the existing
unchanged four-arm comparator. Require clean rank and guard exits. A failure
stops work and the candidate remains disabled. CPU/Gloo contracts cover mode
agreement and sparse requests to the loss reject the fast path; separately
validate actual non-dense fallback before any full-size use. No optimizer,
full model, EP8, throughput or MFU inference can be drawn from these arms.

## Integrated entrypoint gate result

The actual `qsa_native`/`qsa_loss` candidate at commit `23bf55e` completed
A1/A2/B1/B2 on 2026-12-30 09:09–09:13 UTC. Its independent processes used
2K BF16 random tiny multi-document input, EP1/DP2 Megatron MFSDP v2, native
implicit-dense sentinel and MTP; the observing wrapper did not replace QSA
loss. A/A and B/B repeated bitwise and A/B passed the unchanged strict loss
and full local-gradient bitwise test on both ranks. Each rank reported 2514
gradient tensors, of which rank 0 had 1832 empty shards and rank 1 had 665;
all nonempty values were finite and identical. Per-rank mode flags and all
compared source/data/geometry/QSA invariants agreed. Each arm's two ranks
exited 0; guard incidents were empty and all process trees ECHILD. The run
performed no optimizer step, did not use EP8 or real training data, and did
not validate full-size memory or runtime. No full-training performance or MFU
can be inferred, and the shared-K candidate's earlier strict failure remains.

The immutable bundle manifest SHA256 is
`88f0abe07b3f90a91bbdd86e3bab3184df13a51fa1dc7ba28055a2c8c0a48248`;
its probe SHA256 is
`39d70891888d28e6cb1707177924388ea98c76b8ecb24343bf8e6698afcfbe4c`.
Logs, guard outcomes, raw loss/captures, mode/comparison JSON, source bundle,
and hashes of full node-local gradient tensors are archived at
`outputs/flash-next.bbCEKuZ4/runs/qsa-precast-integrated-a01-20261230.tar.gz`;
archive SHA256 `53285e8bc4ecae89f9857537a2757a7a816c62172e9f510526ec5d29f60d3dbb`.
Full gradient tensors remain in `/tmp/qsa-precast-integrated-a01-1230` on
the master node; the archive intentionally excludes those large tensors.

Before any 16-GPU comparison: verify native sparse selection really falls back
unchanged with the switch on, verify mode-agreement failure collectively on
real NCCL/WORLD16, assemble and pin an identical-source A/A/B/B real-data EP8
recipe with QSA/MTP/vision and optimizer enabled, and preflight host and GPU
memory with the extra full-length FP32 Q/K storage. Require both-node exclusive
resource/lock admission, finite loss and all-rank gradients and optimizer
states, repeatability and unchanged strict correctness gates before timing.
Then measure a clean, warmed steady-state window with the original effective
MFU accounting. The guarded launcher currently permits this opt-in only for
node-local no-save diagnostics. This preparation is not authorization to
change an active run; the default remains off.
