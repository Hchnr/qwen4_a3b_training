# Layer-major accumulation: executable CPU prototype

## Goal and current boundary

This is a **synthetic CPU scheduling experiment**, not the Qwen model and not a
training implementation. It explores processing all GA microbatches through a
layer before advancing to the next layer, so one layer's weights can serve all
microbatches. The original order runs a full forward/backward for each
microbatch and can repeatedly materialize the same FSDP unit.

Both scripts run from the repository root and require PyTorch with Gloo:

```bash
OMP_NUM_THREADS=1 python tools/experimental/flash_layer_major_tiny.py
OMP_NUM_THREADS=1 FLASH_TINY_DTYPE=float64 python tools/experimental/flash_layer_major_gloo.py
OMP_NUM_THREADS=1 FLASH_TINY_DTYPE=float32 python tools/experimental/flash_layer_major_gloo.py
OMP_NUM_THREADS=1 python -m unittest tests.experimental.test_flash_layer_major_tiny -v
```

The synthetic workload has four masked, independent sequences, trainable text
embedding, visual projection, main and shifted MTP heads, three residual layers,
12 trainable synthetic experts and actual top-10 token selection, plus a
trainable synthetic indexer objective. No input is truncated. Its indexer
objective is **not the real QSA KL**, visual projection is **not the real
vision encoder**, and its softmax router is **not the production router**.

`flash_layer_major_tiny.py` compares sequential vs grouped scheduling for two
AdamW updates. It checks every gradient, parameter and FP32/FP64 AdamW state
within fixed tolerances in both float32 and float64. Plain grouped per-layer
checkpointing invokes the *simulated* weight materialization callbacks 8→2 per
layer/update (4 forwards + 4 backwards versus 1 + 1). Segmented grouped block
checkpointing invokes them 8→3 (initial forward, backward block replay, layer
backward recomputation). The short, uneven final block is covered. These
callbacks do not execute or count CUDA, FSDP, NCCL or real weight movement.

`flash_layer_major_gloo.py` further shards each synthetic layer tensor over two
CPU ranks, assigns different inputs per rank, calculates global CE/MTP/indexer
loss denominators, globally clips a norm accounting for replicated and sharded
parameters, and checks two AdamW updates. It performs **real Gloo collectives**:
for a selected layer, 16→6 all-gathers and 8→2 full-gradient all-reduces across
two updates, respectively 8→3 and 4→1 per update. The implementation uses an
inefficient full-gradient all-reduce followed by a slice; it is not a real
reduce-scatter. The test covers nonzero clipping and compares every local
parameter, gradient and Adam state in float32 and float64. Rank0/1 maximum
float32 clipped-gradient absolute differences in the recorded run were
9.31e-10/1.86e-9; the tolerance is set before the test. CPU toy results are not
a BF16, CUDA, EP, checkpoint/restart, communication performance, or MFU claim.

## Capacity model: actual Qwen dimensions, not measured peak

The released Flash-Next text config has 48 trunk layers, hidden size 2,560 and
four mHC residual streams. The current VL adapter repeats its decoder input
to a width of 10,240. With S=2,048, GA=4 and BF16, one logical mHC input per
layer per microbatch has a payload of 40 MiB; retaining it for all 48 layers and
all four microbatches is **7.5 GiB/rank**. The one-microbatch payload is
1.875 GiB. These are payload calculations, not measured allocator peaks or a
claim that actual baseline execution retains exactly those tensors.

For an idealized checkpoint block of K=6 or 8 layers, holding all block inputs
plus K replay inputs at once gives `(ceil(48/K)+K)*4*40 MiB = 2.1875 GiB` of
logical mHC input payload, before output heads, images, QSA/indexer, routing,
RNG state, MTP, full expert weights, activations inside a layer, communication
buffers, allocator fragmentation or aliasing. Actual runtime and recomputation
may be higher or lower. OMP8's smallest observed GPU headroom was about
2.4 GiB, so neither schedule may be assumed to fit. Instrument actual CUDA
allocated/reserved, device/NVML peak, allocator retries and non-PyTorch memory
at each phase, for every rank and repeated steps, before enabling the method.

## Integration requirements before a 16-GPU MFU claim

1. **Preserve the real workload.** Keep all Action58 images, packed sample
   boundaries, padding masks and positions; preserve vision, the real top-10
   expert routing, 12 trunk plus one MTP trainable QSA KL terms, MTP CE and all
   currently trainable parameters. Real data and per-objective global token
   denominators must match the baseline; do not drop or truncate samples.
2. **Do not insert this autograd function directly into MFSDP.** The CPU
   prototype uses detached parameter proxies; they do not execute the native
   FSDP parameter hooks and cannot by themselves update real shard gradients.
   Implement a distributed weight handle and verified reduce-scatter path that
   preserves original parameter identity/aliasing, optimizer ownership, FSDP
   callbacks, stream lifetime and rank-collective ordering. Handle recompute,
   prefetch, empty experts, multiple EDP groups and all 13 indexer gradients.
3. Replay each sample's RNG and transformer-engine tracker states for block
   checkpointing; verify document boundaries, MTP shifts, image order and PLE
   convolution/state reset. Use one complete optimizer transaction, global
   finite checks, gradient normalization and clipping; a failed rank must not
   publish or resume a partially updated state.
4. Run actual BF16 two-rank MFSDP/GPU tests with multi-step parameter, gradient,
   FP32 master/m/v, loss and exact per-token routing coverage, including both
   prefetch modes and checkpoint/resume. Then test EP8/EDP2/WORLD16, before an
   180B trace-driven A/B with the same data, precision and loss. Record true
   per-phase collective counts, bytes, CUDA/NVML memory and synchronized wall
   time; compare effective token/s and MFU with the same FLOPs convention.
5. A possible next optimization is bounded stream-overlap of full-weight
   prefetch and deferred reduction with computation, plus copying completed
   *final-microbatch* gradients to host during remaining backward work. The
   existing update does global normalization and clipping before the CPU AdamW
   step; early offload must either wait until those operations or faithfully
   apply both scales on the staged raw gradients after the global norm is known.
   It must use explicit CUDA events and memory ownership, preserve overflow and
   `grad is None` behavior, and prove CPU-side rounding and complete rollback.
   Full FP32 gradient staging is about 32 GB/rank (about 256 GB per eight-rank
   node); cgroup, pinned-memory, NUMA and page-cache pressure make this a
   hypothesis requiring separate admission and measurement, not a free buffer.

The reference remains 16×H100, BF16, the current nonpadding-token model-FLOP
convention. At the existing GA4 workload, the 20% target implies a 16.5×
throughput improvement over the approximately 1.212% best conditional result;
the estimates above are not a prediction that grouped scheduling achieves it.

## BF16 gate, RNG replay and 13 mock KL terms

The same WORLD2 CPU/Gloo sharded prototype also has a BF16 compute-weight
mode with separate **FP32 CPU master, m, v and Adam step**. Its existing
float32 gate is unchanged: elementwise `rtol=2e-4, atol=2e-5` for loss,
clipped gradients, parameters and every FP32 Adam state, for two updates. The
experiment **fails** that gate, with 19/23 failed fields on rank 0/1, maximum
clipped-gradient absolute difference 6.10352e-5 and first-update MTP BF16
weight maximum difference 0.00100708. Raw results are retained in
`tests/experimental/fixtures/layer_major_bf16_initial_failure.json`. The
reported threshold is the prior toy float32 elementwise threshold, not a
pre-existing production BF16 acceptance criterion. The failure is not
waived or attributed to any specific operation.

This BF16 CPU toy accumulates/all-reduces its layer gradient in BF16. It does
**not** model the pinned production MFSDP's FP32 gradient/reduction path, so
the result neither proves nor rules out a real BF16 implementation. The Adam
masters and moments are verified to be FP32. Its main entry point exits 2 when
either rank fails the numerical gate. `test_bf16_fp32_master_reports_failure...`
passes when reporting and exit status correctly reflect the actual result; it
must not be interpreted as a passing BF16 numerical comparison.

`flash_layer_major_rng_kl.py` independently exercises 13 synthetic KL heads
with `[sequence, 13, classes]` teacher tensors, 12 trunk query masks and one
shifted MTP mask. It all-reduces each head's own denominator across two Gloo
ranks. The fixture uses independent packed-document segments and padding;
across its eight sequences the global counts are `[19]*12+[12]`. Teacher
values are detached and all 13 student/indexer heads have finite nonzero
gradients. Two FP32 AdamW updates, loss, gradients and all optimizer states
pass the same `2e-4/2e-5` gate; the observed maximum gradient difference is
9.31323e-10.

For the same CPU BF16 mock, each schedule has also been compared with itself
over two updates (`FLASH_TINY_COMPARISON=baseline_aa` and `grouped_aa`). Both
two-rank A/A pairs had zero elementwise-unequal recorded fields and zero
gradient difference; their raw results are in the adjacent `fixtures`
directory. This identifies a scheduling-associated difference in this
deterministic CPU mock, but does not isolate the specific arithmetic operation
or show that production BF16/GPU has the same behavior. In particular, the
mock reduces and accumulates the full layer gradient in BF16; the target
production path uses FP32 main gradients/reduction and must be tested
independently. Do not weaken the existing gate or remove the failed A/B result.

### FP32-gradient proxy ablation

Two additional CPU/Gloo ablations use the same samples, update count, clipping
and thresholds as the failed BF16 A/B. They keep BF16 compute and maintain
FP32 Adam masters/m/v. Their source and raw JSON fixtures are included; they
are not production implementations.

* `FLASH_TINY_FP32_SHARD_PROXY=1` changes **only** the three sharded synthetic
  layer tensors to FP32 autograd leaf/gradient proxies. The full compute tensor
  is cast to BF16 before each Gloo all-gather and BF16 model values are
  restored after each master update. The sharded gradient reduction and
  accumulation are FP32; embedding/vision/head/MTP proxies and their
  gradients remain BF16. The same gate still **fails**: 10 fields on each
  rank exceed the threshold, all in vision/head/MTP, versus 19/23 in the
  original BF16-gradient mock. The greatest clipped-gradient difference is
  3.05176e-5; first-update MTP BF16 weight maximum difference remains
  0.00100708. A lack of shard fields exceeding this threshold is not a proof
  of exact shard gradients or of the production path.
* `FLASH_TINY_FP32_ALL_PROXY=1` changes **all** synthetic trainable tensors to
  FP32 autograd proxies. Each forward uses BF16 casts, and each proxy's value
  is explicitly rounded to BF16 then stored back into FP32 after an update.
  All gradients and Adam master/m/v are checked as FP32. With the same two
  updates and gate, both ranks **pass**, all recorded tensors are elementwise
  equal and the maximum gradient difference is zero in this deterministic
  CPU run. The tensor proxies themselves occupy FP32 storage; they are not
  physical BF16 FSDP parameter shards, and no real HBM savings is implied.

The ablations support low-precision gradient accumulation/collective order as
one contributor in this toy. They do not pinpoint every rounding operation,
prove equivalence across other seeds or shapes, or justify relaxing any
threshold. The prior BF16-gradient A/B remains a failure.

The pinned actual OMP2/8 adapter reports `main_params_dtype=BF16`,
`main_grads_dtype=FP32`, `grad_comm_dtype=None`, and `grad_reduce_in_fp32=True`.
The pinned `parameter_group.py` resolves the unspecified communication dtype
to the FP32 main-gradient dtype. Dense and expert strategies are each
`optim_grads_params`; with the configured one optimizer instance, expert
shards use the actual expert-DP mesh, which is EDP2 under EP8, whereas dense
parameters use DP16. This source/log check does not observe every live GPU
buffer. The toy's FP32 leaves, Gloo full all-reduce/slice, early loss
normalization, FP64 norm, synthetic routing and absence of CUDA streams do not
model native BF16 weights, TE/FSDP hooks, EP8 all-to-all, per-microbatch
inner reduce-scatter or the production final loss normalization and clipping.
In particular, real QSA, MTP and vision must participate in the BF16 GPU
comparison before any production acceptance.

The same fixture has three CPU dropout layers. It records the canonical
sample-major RNG state for each `(sample, layer)` and restores it inside each
replayed layer; it checks that the reference consumes exactly the reserved
sequence and recomputation does not change the caller's final RNG state. This
contract assumes the toy's entire dropout stream is known and fixed; it is not
evidence of correct CUDA/Transformer Engine RNG tracker handling. The KL is
computed from synthetic logits with segment-shaped masks, not real QSA
selection, compressed teacher probabilities, mHC, or attention kernels. It
does not supersede the full-model numerical acceptance gate.

The sharded prototype includes an explicit NCCL/BF16 code path with two CUDA
devices and FP32 CPU master/state. It has only passed CPU argument-gate and
syntax tests and **has not run on GPU**. It is deliberately not a complete
launcher: only run it after independently obtaining and verifying exclusive
GPU locks and a process/memory guard; the raw command below provides no such
protection and is included to identify the future entry point, not as proof of
readiness:

```bash
FLASH_TINY_BACKEND=nccl FLASH_TINY_DTYPE=bfloat16 OMP_NUM_THREADS=1 \
  python tools/experimental/flash_layer_major_gloo.py
```

Before real MFSDP integration, in addition to the requirements above, replace
the toy's detached leaf proxies with an owner-aware autograd protocol. Make
the production FP32 main-gradient accumulation and reduction semantics
explicit; preserve FSDP's original parameter objects, per-group
`post_accumulate_grad` hooks, delayed weight-gradient ordering, `no_sync`
inner/outer reduction rules, `finish_grad_sync` and optimizer shard binding.
The all-reduce/slice in this toy must become a correctly ordered asynchronous
reduce-scatter, with one WORLD-consistent collective order per process group
and CUDA event/storage lifetimes covered by failure injection. Pass the real
13 KL geometry, CUDA/TE RNG and multi-step BF16 tensor comparisons before
performing any 16-GPU MFU trial.
