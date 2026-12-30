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
