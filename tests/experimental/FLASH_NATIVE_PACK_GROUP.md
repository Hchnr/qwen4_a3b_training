# Merge GA microbatches into one native packed sequence: preflight

This is an experimental **CPU-only data transform**, not a training recipe.
It merges the real prefixes of multiple fixed-length MBS=1 inputs in original
order and appends a single padding segment to a fixed target length. It never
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
* explicit rejection when the target length would truncate a valid token,
  missing mRoPE, inconsistent image grids or misaligned visual patches.

The images and inputs are synthetic. No real vision encoding, mRoPE kernel,
QSA block selection or KL, GDN recurrence, routing, FSDP, GPU or MFU is tested.
A one-segment padding tail still causes compute and expert routing; excluding
padding from the loss does not demonstrate that it is free.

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
