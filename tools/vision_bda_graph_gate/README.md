# Experimental vision BDA CUDA Graph gates

This feature is opt-in and has **not yet passed either CUDA gate**. The scope
is only unfused, zero-dropout vision bias/add/residual with BF16 activations;
full-layer CUDA Graph capture is disabled. Dtype casts and x+bias stay eager
in the native order; only the final residual addition is captured. The graph
returns a fresh output and the eager caller clones it before any following graph.
Runtime guards reject mutation, unsupported dtypes/factories, and output/input
aliasing. These gates do not replace an eight-rank FSDP2 end-to-end comparison.

On an exclusively reserved idle H100 node, after exporting the recovered
Megatron and Python environment, run in order:

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-vision-bda-graph-1229
cd "$repo"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$repo/src:/tmp/qwen4-kickoff-megatron"
export QWEN35_BENCH_BASE="$b"
py="$b/runtime-recovery-1741/venv/bin/python"
"$py" tools/vision_bda_graph_gate/legacy_bias_regression.py
"$py" tools/vision_bda_graph_gate/bda_exact.py
"$py" tools/vision_bda_graph_gate/gate_multi.py \
  --config "$repo/configs/run/qwen35_bf16_16128_g32_flashqla_core21_compact_lrope_visionstack_bdagraph_validate24.toml" \
  --checkpoint "$b/init-recovered/iter_0000000" --bda-graph --updates 3
```

The first process passes only when the retired full-BDA graph reproduces its
native bias-microbatch overwrite error; it records whether bias.grad is in the
current graph tree, without printing tensor contents or addresses. The second
requires bitwise native-vs-graph BDA outputs, input/parameter
gradients and three GA4 bias updates, no autograd-saved tensors and actual
graph replay. The third uses three original BF16 vision layers, two THD frame
layouts, checkpoint replay, all parameter gradients and three GA4 updates;
its full-layer tolerance is documented in `gate.py`. Any failure rejects the
candidate. Record peak memory and separately validate eight-rank ownership,
loss/gradients, learning updates, input fingerprints and performance before
using it in a training benchmark.

## Uncaptured native-vs-native repeat

If the three-layer gate reports an update-delta mismatch, run an independently
scheduled control using the same checkpoint, inputs, seed and thresholds:

```bash
"$py" tools/vision_bda_graph_gate/gate_multi.py \
  --config "$repo/configs/run/qwen35_bf16_16128_g32_flashqla_core21_compact_language_rope_visionstack_validate24.toml" \
  --checkpoint "$b/init-recovered/iter_0000000" --baseline-repeat --seed 132 --updates 3
```

Both sides remain uncaptured and the gate rejects any candidate graph replay.
The existing tolerances are unchanged. Each BF16 weight update is rounded on
write before the gate computes `after.float() - before.float()`, so a small
gradient difference near a rounding boundary can yield a much larger relative
delta error; full-weight, gradient and delta results must all be reported.
On a delta failure the log records aggregate disagreement counts and norms,
not raw tensor contents. Repeat with separate seeds to measure variability;
do not interpret a single control as proof of candidate correctness.

## Three-lane FSDP2 / GA4 / FP32 Adam diagnostics

`fsdp_adam_metrics.py` is a diagnostic, not a PASS gate. After coordinating
exclusive GPU use, for example with two local ranks and a fresh output path:

```bash
export CUDA_VISIBLE_DEVICES=0,1
"$py" -m torch.distributed.run --standalone --nproc-per-node=2 \
  tools/vision_bda_graph_gate/fsdp_adam_metrics.py \
  --config "$repo/configs/run/qwen35_bf16_16128_g32_flashqla_core21_compact_lrope_visionstack_bdagraph_validate24.toml" \
  --checkpoint "$b/init-recovered/iter_0000000" --world-size 2 --updates 3 \
  --output /path/to/new/unique-diagnostic-output
```

Two independently constructed uncaptured models and a captured candidate get
the same BF16 checkpoint parameters, synthetic input activations and upstream
gradients. Three real vision blocks use the authentic THD frame layouts, FSDP2
decoder ownership, four-microbatch resident accumulation and TE FusedAdam
FP32 master remainders and FP32 moments. Each rank writes JSONL records with
both trial-vs-baseline comparisons: all inputs, outputs, input and parameter
gradients, clipped FP32 shards, and every FP32 master/moment and BF16 weight
after each update. Records contain max absolute error, relative L2, reference
and error norms, and nonfinite counts. A zero reference norm yields null
relative L2 if the error is nonzero. BF16 update deltas are never a stopping
criterion. A `complete_metrics_only` record is not a correctness decision:
replay counts and all per-rank metrics require independent review.

The test uses synthetic activations rather than end-to-end VLM data, and 2-rank
FSDP is only a preliminary run: neither establishes 8-rank equivalence nor
proves training correctness. The CPU/Gloo integration test verifies only the
instrumentation's FSDP gradient stages, not CUDA graphs or GPU Adam.
