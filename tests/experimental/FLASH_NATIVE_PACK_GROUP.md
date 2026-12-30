# Merge GA microbatches into one native packed sequence: preflight

This is an experimental **CPU-only data transform**, not a training recipe.
It merges the real prefixes of multiple fixed-length MBS=1 inputs in original
order and appends bounded padding segments to a fixed target length. It never
truncates real tokens. It keeps every original document boundary, CE labels,
supervision mask, explicit mRoPE positions, image-grid order and visual-patch
order. Images are not moved between ranks; the `PackSource` spans make all
input/token/label/position/grid/patch slices recoverable.

Run the boundary regression from the repository root:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src \
  python -m unittest tests.experimental.test_flash_native_pack_group -v
```

The CPU tests cover variable-length, multi-document, padded toy inputs and:

* exact token, label, supervision, mRoPE and image-grid/patch slices;
* a document-local causal attention mask, including no attention across
  original documents or microbatches;
* a deliberately simple segmented scalar recurrence, including perturbing
  previous microbatches to check reset. It is **not** Gated DeltaNet;
* the actual project `shift_mtp_inputs` and `mtp_supervision_mask` at every
  real position, CE values and gradients on preassigned logits, and the actual
  `batch_loss_counts` CE/MTP/13-QSA denominators;
* production `TokenBatch` and multi-document `collate_microbatch` padding,
  CPU native QSA block selection per document, and rejection of deliberately
  crossed document IDs or noncausal bits. These do not run QSA GPU attention;
* explicit rejection when the target length would truncate a valid token,
  missing mRoPE, inconsistent image grids or misaligned visual patches.

The images and inputs are synthetic. No real vision encoding, mRoPE kernel,
QSA block selection or KL, GDN recurrence, routing, FSDP, GPU or MFU is tested.
Padding still causes compute and expert routing; excluding
padding from the loss does not demonstrate that it is free.

## Pending real MFSDP tiny probe

`tools/experimental/flash_native_pack_mfsdp_tiny.py` is a **prepared source
prototype only**. It has passed `py_compile` and the separate CPU packing/gate
tests; it has not been imported in the target training venv, launched under a
GPU guard, or exercised on GPU. Do not treat it as a runnable or validated
experiment until those steps pass. The prepared two-GPU wrapper in
`tools/flash_native_pack_guard/` snapshots and pins sources, runs an independent
A/A audit before A/B, observes GPU and node memory, and links rank failures to
owned-rank cleanup. Its CPU failure tests pass, but GPU PID namespace ownership
is explicitly **unproven**: inventory anomalies abort instead of asserting
ownership. Only start it on verified idle devices after the current job ends.

To prepare a snapshot without starting the GPU experiment, from a clean clone:

```sh
PYTHONDONTWRITEBYTECODE=1 python tools/flash_native_pack_guard/prepare_bundle.py \
  --repo "$PWD" --output /tmp/flash-pack-snapshot-UNIQUE
```

The output includes the required manifest hash. After verifying the node's
GPUs 0 and 1 are idle, its pinned model, Megatron source and training venv are
available, and no concurrent training is using them, run the snapshot's
`guard/pair.py` with `--out /tmp/flash-pack-result-UNIQUE`,
`--manifest-sha256 HASH`, `--base-port PORT`, `--node 0` (or `1`),
`--recompute 0` and `--prefetch default`. The controller requires a fresh
output directory; it launches A/B only after both A/A ranks finish cleanly and
the independent A/A audit passes. No throughput or MFU can be measured here.
The helper hard-codes the currently pinned training venv and node-local
`/tmp/qwen4-kickoff-megatron`; missing or changed dependencies fail closed.

The intended two-phase experiment uses the actual 48-layer random proxy VL
builder, Megatron MFSDP v2, BF16 model weights, FP32 main gradient and gradient
communication, native `flash_next_forward_step`, native mixed-loss numerators
and `finalize_model_grads` with the real global CE divisor. WORLD=2×EP with
EP=1, 2 or 8 and EDP2 is accepted; topology is checked after initialization.
Each rank constructs four fixed 96-slot synthetic `TokenBatch` microbatches
with two independently shifted image-containing documents, real lengths
88/80/72/64 and per-document mRoPE resets, and repacks them into one fixed
384-slot sequence. The four inputs have 304 nonpadding tokens and 80 padding
slots; repacking preserves both totals while repartitioning the padding.
The source max segments are 44/40/36/32; the packed padding segments are
44/36 and the packed max is 44. Previous one-piece tail would have made the
max 80, potentially changing the QSA dispatch; this is physical work, not
extra effective tokens. Per-rank reports record actual native selection type
and whether the dense child was observed; `SPARSE_OR_UNKNOWN` must not be
reported as a specific sparse backend. Trainable vision, PLE outside the frozen table, MTP, all 13 QSA
indexers and actual Top10 routers are required. Tiny QSA may fall back to
dense and the inputs are not Action58.

First run `FLASH_NATIVE_PACK_TINY_MODE=baseline_aa` to compare the same GA4
path against itself from independently retained model and Adam states, restoring
CPU/CUDA/TE RNG at the comparison start. Only if this reference is understood
should a separate `FLASH_NATIVE_PACK_TINY_MODE=ab` attempt compare native GA4
and one packed forward/backward. Both modes intend two sequential updates,
keeping each trajectory's BF16 shards and FP32 master/m/v/step separately.
They require matching CE/MTP/13 KL, all 13 indexer and main group gradient
coverage, unchanged frozen table, pre- and post-clipping gradients, global
gradient norm, BF16 weights, FP32 Adam states, RNG state and registered-buffer
state. All valid-token routing maps must contain exactly Top10 entries and
match exactly per token; padding routes are excluded. Strict fixed pre-run
gates include gradient relative L2 and per-tensor max of 5%, weight/master
relative L2 of 1% and max absolute 0.0021, m 5%, v 10%, and loss relative
L2 0.5% plus max absolute 1e-5. These gates are deliberately stringent;
failure is preserved rather than made to pass by retuning thresholds.

The tiny `TokenBatch` uses the same fields as Action58's collator but synthetic
images, supervision and positions; it does not read Action58, and the output
of the experimental packing helper is a minimal forward-compatible object,
not a production `TokenBatch` or transactional data-loader integration.
Real collator inputs may have variable numbers of documents/images, variable
grid geometries, and precomputed or absent mRoPE. The prototype currently
rejects absent mRoPE and empty visual inputs instead of silently guessing.

The script accesses real model/FSDP internals and performs a standalone pair
of optimizer updates; it still lacks a GPU-verified launcher, GPU failure-injection
run, production data iterator, checkpoint/recovery and true 180B workload.
Its packing guard checks every source tensor slice, image grid/patch order,
document boundaries and padding. CPU tests exercise production MTP shifting
and 13 KL denominator counts, not the actual GPU QSA kernels. The model's
mutable PLE n-gram Python metadata and the real CUDA/TE RNG and vision/QSA
behavior remain unverified; a GPU A/A and A/B cannot be inferred from CPU tests.

Two initial GPU A/A attempts failed the unchanged-buffer gate because the
native visual RoPE registered `vision_model.rotary_pos_emb.inv_freq` lazily.
Both ranks reported the same float32[4] hash after the reference and throughout
the candidate. The diagnostic now initializes this single nonpersistent cache
before either trajectory by calling the model's actual `rot_pos_emb` method
on every source image grid; it checks all positions/values, the added buffer's
identity, every other registered buffer, all parameter hashes and CPU/CUDA/TE
RNG states. The original whole-model post-forward buffer gate remains intact.
This setup is specific to the pinned implementation; it is not a general
exemption for changed buffers or a claim that unregistered TE state is captured.

The first actual A/B failed at update 1: both ranks observed differing RNG
states after backward, and rank 1 failed the fixed 1% weight/master relative
gate on three GDN A_log shards. No update 2 or throughput was measured. The
old records contain only one undifferentiated RNG failure flag; they cannot
establish which generator changed. The next diagnostic seeds the CPU generator
per rank before the existing Megatron CUDA tracker seed, then records SHA256
for CPU, CUDA and all named Megatron tracker states at each microbatch forward,
backward and finalization. It also records exact small A_log tensors before and
after the optimizer, gradients, clipped gradients and Adam moments for layers
0, 17 and 42. It does not record any unregistered TE internal RNG that is not
owned by the Megatron tracker. The checks and fixed numeric thresholds are
unchanged; a fresh GPU attempt is required to collect these details.

## Actual WORLD2 diagnostic, 2026-12-30

The no-recompute `23293ac` snapshot passed two BF16 A/A optimizer updates on
both ranks and independently audited clean exits. The 4×96-vs-384 A/B failed
on update 1 at the unchanged thresholds; update 2 did not run. CPU RNG and
the three named Megatron tracker states matched after the compared backward;
the default CUDA RNG did not. It advanced after each real forward, with the
same state after the first baseline 96-slot forward and the packed 384-slot
forward; baseline invoked four forwards, packed invoked one. No change was
observed at the recorded backward or gradient-finalization boundaries. These
snapshots do not identify the actual random operator or any TE RNG outside
the captured tracker.

Rank 1 also failed the 1% relative L2 limit for three GDN A_log weights and
FP32 masters. Each weight difference was dominated by one gradient element:
after clipping, reference versus packed was approximately -7.74e-8 vs 0,
-3.87e-7 vs 0, and -5.80e-8 vs +1.55e-7. With the diagnostic Adam learning
rate 0.001 and epsilon 1e-8, the corresponding master differences were
0.000886, 0.000975 and 0.001792. The complete reference shard norms were
0.04489, 0.05470 and 0.04345, so this is a tiny per-element gradient effect,
not a vanishing whole-shard denominator. The results do not establish why the
BF16 computation produced those differences.

All 13 QSA indexer and vision/MTP/PLE/head gradient groups were observed;
for this tiny shape the native QSA selections invoked the dense child. Per
rank, both paths used 304 real and 80 padded physical tokens. GPU polling
observed a peak of 10,949 MiB per device during A/B, not an MFU measurement.
The full source snapshots and logs are preserved in
`/share-mixed/project/eai_pwm/home/hcr/tmp/flash-native-pack-evidence-23293ac-1230.tar.gz`
(SHA256 `13e7371d91a7efb3714470e46fff755660ca02b5ac7d4ed02b69be3be54f0675`).
Earlier failed A/A and first A/B are in
`/share-mixed/project/eai_pwm/home/hcr/tmp/flash-native-pack-evidence-99e0b49-1230.tar.gz`
(SHA256 `6fdee4bdcaee83ce5dce3a8328ab896b2ab1480516e1589900b10bf44df3b2c5`).
No real Action58 or 180B correctness follows from this synthetic experiment.
Its route and tensor captures synchronize/copy to CPU and invalidate any
timing comparison. Runtime failure of one rank may require the external
supervisor to stop its peers. It cannot produce MFU or validate the broader
layer-major block scheduler and must be validated on two ranks before any EP8
test. If a pinned API assumption, route geometry or FSDP execution-order check
fails, record the failure; do not change gates or silently disable hooks.

## Why this is a relevant FSDP experiment

A packed sequence containing the same GA4 real examples can traverse the
existing decoder with one native module call per layer instead of introducing
new custom-autograd FSDP hooks. It is **long-sequence repacking**, not a
layer-major implementation or a proof that all-gathers are reduced in the
actual stack. The physical/global sequence batch size becomes one packed
sequence per rank rather than four individual sequences, so consumed-sample
and learning-rate accounting must track the original examples separately.
The full global CE/MTP/QSA denominators must match across both runs, and
optimizer update frequency must remain identical.

Shortest real verification is a random 48-layer Flash-Next tiny model using
actual Megatron FSDP v2, BF16 compute, FP32 main gradients/communication,
original visual + 13 trainable QSA + MTP path, true Top10 routing and EP/EDP.
Compare GA4 four original forwards/backwards with one packed forward/backward,
matching source input/images and pre-update RNG; use native
`calculate_per_token_loss` and `finalize_model_grads` and predeclared gates for
loss, selected experts **per valid token**, FP32 gradients, BF16 weights and
FP32 master/m/v/step. Include heterogeneous document lengths, final padding,
49-layer router/indexer coverage, saved/restored RNG, multiple updates and a
baseline A/A control. Observe per-rank collectives and memory, with prefetch
both off and the actual default. A CUDA tiny pass does not prove production
180B semantics, checkpoint/restart, cold data performance or MFU.

**Do not run this against the 180B 4K recipe yet.** Several actual 4K attempts
already hit CUDA OOM in first-step gradient finalization despite CE64 and head
recompute; another completed 50-step 4K/GA1 result existed but exited 143.
Neither proves that packing 4×2K into 8K fits. Prove tensor boundary semantics,
FSDP order, actual QSA/vision/GDN and per-rank peak GPU memory first; do not
change model scope, input content, objective or the fixed MFU accounting to
claim improvement. Keep both successful and failed results.
