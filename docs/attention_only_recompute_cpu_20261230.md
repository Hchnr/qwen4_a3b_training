# Attention-only replay versus full-layer replay: CPU synthetic diagnostic

This is an offline CPU research experiment only. It does not change the model,
training entrypoint or production recipe. It records no GPU timing, MFU, or
real-model memory claim. The prior MoE-only strict gate remains failed.

The selected synthetic layers perform `attention + MoE(attention)` with a QSA-
like auxiliary branch, 12 toy experts with real Top-10, GA4 and two AdamW
updates. A checkpoints the whole layer. B checkpoints only attention and its
auxiliary scalar, leaving MoE eager. A0/A1 and B0/B1 are independent identical
deep copies within the same process and fixed seeds; this is not independent
process or distributed validation. PyTorch `2.12.0a0+0291f960b6.nv26.04.48445190`,
CPU, one intra-op thread, FP32. Full loss, gradients, parameter values, AdamW
step/m/v and RNG use the original bitwise gate. Both A/A and B/B pass exactly
for one selected layer and four selected layers; A/B fails exactly in both.

| Selected layers | Step | Mismatching gradient tensors | Gradient max absolute difference | Max per-tensor relative L2 |
|---|---:|---:|---:|---:|
| 0 | 1 | 1 | 6.103515625e-5 | 5.177471e-9 |
| 0 | 2 | 2 | 4.8828125e-4 | 1.074575e-7 |
| 0,2,3,4 | 1 | 8 | 2.44140625e-3 | 6.602571e-7 |
| 0,2,3,4 | 2 | 5 | 4.8828125e-4 | 1.074575e-7 |

`relative L2 = ||A-B||_2 / max(||A||_2, ||B||_2)` is independently computed per
nonidentical tensor in float64; the displayed maximum is across tensors, not
an aggregate model norm. Loss, RNG, and parameter values were exactly equal on
these two updates, but AdamW exp_avg and exp_avg_sq were not in the tensors
corresponding to affected gradients; their raw differences remain in the JSONL.
These observations do not prove acceptable training drift or checkpoint recovery.

`flash_attention_only_cpu_probe.py` exits **1** on the observed A/B strict
failure, **2** if an A/A or B/B control fails, and 0 only if all pass. The
recorded output is at shared tmp `flash-attention-only-cpu.CynrWZmE/comparison.jsonl`.

## Hook diagnostic is not causal

An attention gradient hook plus dispatcher trace initially showed no difference
in observed layer-0 attention gradients over four microbatches. Dispatcher
tracing itself preserved the hooked losses and gradients, and hooked A/A passed.
However, comparing the hooked baseline against the same baseline **without**
any hook revealed one changed vision projection gradient (max abs
6.103515625e-5). The hooked B matched its own hookless result. Therefore the
hook changes the original baseline, and neither the apparent matching attention
gradients nor its numeric add-expression matches can locate or rule out the
original divergence. `flash_attention_only_cpu_diagnose.py` explicitly labels
this result `DIAGNOSTIC_ONLY_NOT_CAUSAL`. Its output is at shared tmp
`flash-attention-only-cpu.CynrWZmE/hook-diagnostic.json`.

## Before a real-model trial

There is currently no actual TransformerLayer attention-only implementation:
the toy splits the layer with a test-only monkeypatch. Real QSA auxiliary output,
Megatron RNG tracker, delayed wgrad, FSDP collector/prefetch and attention/MoE
module boundaries must be reviewed first. In particular, no assumptions about
the available 2.27 GiB NVML sampled headroom, saved activation bytes, EP8/EDP2,
or speed follow from this CPU experiment.

The original bitwise gate is not relaxed. A separate BF16 exploration may be
pre-registered before observing any new GPU result, without making it a
production acceptance gate. A proposed independent gate is recorded in
`attention_only_bf16_preregistration.md`; it remains **NOT EXECUTED**.
