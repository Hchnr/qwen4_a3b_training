# BF16 attention-only replay exploration: proposed, NOT EXECUTED

This is an independent exploratory acceptance plan written before any BF16 GPU
result for attention-only replay. It does **not** amend the earlier bitwise
gate, which remains failed in the CPU synthetic experiment. Passing these
exploratory checks would not by itself authorize production, claim convergence,
or establish MFU. Abort rather than change thresholds after seeing results.

## Scope and paired arms

First implement an isolated, default-off research path for one selected non-PLE
trunk layer; do not monkeypatch production modules. Verify the actual Megatron
TransformerLayer attention/MLP split, QSA scalar KL autograd, RNG-tracker and
Transformer Engine/FSDP module collector for that exact layer before GPU use.
Reject unsupported PLE, dynamic graph/capture, delayed wgrad, non-BF16 or
unknown FSDP source, missing loss and unsupported wrappers. Full replay A and
attention-only B must use the same code snapshot and differ only in the
diagnostic mode. Keep MTP/vision/frozen-Engram settings and real Top-10.

Initial diagnostic: one node, WORLD2/EP1/DP2, 48-layer small model, fixed 2K
packed synthetic input, GA4 and fixed global loss denominator; independently
launch A1, A2, B1, B2 with identical initial model/optimizer, data, RNG, CUDA
math and collective settings. Gate each launch on GPU identity, dedicated
locks, pinned source/dependency fingerprints and resource limits. Record all
nonempty owner shards plus explicit empty-shard inventories, all loss terms,
per-layer selected expert IDs and QSA selections. Include at least two actual
optimizer steps and verify normal process exits and complete child reaping.
Failure or missing/unsupported tensor means INCOMPLETE, not a pass. This does
not stand in for a later EP8/EDP2 test or the real 180B workload.

## Exact gate: unchanged

Require independent A1/A2 and B1/B2 loss, routes, all gradients, FP32 master,
AdamW m/v/step, BF16 parameter values and RNG state to be bitwise equal within
each pair. Then apply the same bitwise gate to A1/B1. Any A/B difference means
the original gate **FAIL**, even if the separate exploratory gate below passes.
If either A/A or B/B fails, stop comparison and report INCOMPLETE. Preserve
first mismatching parameter/element, dtype and all finite/nonfinite counts.

## Separate exploratory numerical gate

Only if both exact repeatability controls pass, independently compare A1/B1 and
A2/B2, every rank and every step, under these precommitted bounds. Use FP64 for
the comparison calculations; all reported gradients and optimizer states remain
the actual execution dtype. No dropped/omitted shards, nonfinite values or
skipped updates are allowed.

* Every model scalar loss term, including each of 13 QSA KL terms and MTP, must
  satisfy `abs(A-B) <= 1e-5 + 1e-3*abs(A)`. Top-10 expert identities, each QSA
  selected-block mask, input/labels/masks, document packing and RNG state must
  be exactly equal. Report logits/probability differences separately.
* For **every** nonempty tensor in input gradients and trainable parameter
  gradients, define `N=max(||A||2,||B||2)` in FP64. If `N >= 1e-6`, require
  `||A-B||2/N <= 2e-3`; otherwise require `max_abs(A-B) <= 1e-6`. Report both
  aggregate owner-aware relative L2 and maximum per-tensor relative L2;
  aggregate success cannot conceal a failing tensor.
* Apply the same per-tensor normalized rule to FP32 Adam m/v and to FP32 master
  **update deltas** (after minus before each successful step); optimizer step
  counters must match exactly. For every updated BF16 weight element require
  `abs(A-B) <= 1e-7 + 2^-7*max(abs(A),abs(B))`. This is a relative-plus-absolute
  bound, not a claim of exactly one BF16 ULP.
* For each mode separately, save after update 1 and compare update 2 from an
  independent restored process with the uninterrupted reference, including
  model, optimizer, RNG and data/scheduler state. Apply the same per-field
  thresholds above, require exact routes/counters, and report strict bitwise
  equality separately. A diagnostic no-save path cannot satisfy this gate.

These bounds are an engineering screening proposal, not a statistical or
convergence guarantee. They intentionally cover near-zero tensors and each
expert/owner independently; thresholds are frozen before a GPU run. Any gate
failure stays recorded even if a different future gate is separately proposed.

## Memory and actual performance, later

Record rankwise allocated/reserved/NVML, allocation retries and host memory at
matched boundaries, and retain OOM first error. Do not assume that the previous
2.27 GiB sampled headroom is a safe bound. Only after the above contracts and
separate real EP8/EDP2, 180B input/gradient/optimizer and save/recovery checks,
compare an unprofiled 16-rank same-input 50-step window and report non-padding
token/s and model-FLOPs MFU with the same denominator and caveats. Do not infer
the real activation footprint or speed from a CPU model or change in kernel
call count. No such hardware test has been run for this candidate.
