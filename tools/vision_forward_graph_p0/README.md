# Forward-only vision graph: disposable feasibility diagnostic

This directory does not modify the training recipe or enable a feature. The
real TE/FSDP production backend remains fail-closed: the instrumentation
cannot prove the absence of opaque Transformer Engine state, all FSDP storage
side effects, or full-VLM equivalence.

`real_te_diagnostic.py` is an explicitly exploratory, metrics-only GPU probe.
It builds two uncaptured baselines and one graph candidate from the same BF16
checkpoint. It uses one or three actual visual layers on two-rank FSDP2, GA4,
three or more FP32-master/FP32-moment TE FusedAdam updates, real THD frame
boundaries, and synthetic input activations/upstream gradients. Capture is
restricted to an individual native layer's no-grad checkpoint forward; the
native reentrant checkpoint executes the original layer and original FSDP
parameters again with gradients in backward. The three-layer variant has
three **independent layer graphs**, not a grouped or whole-stack graph. It is
not compiled like the production training recipe and is not a throughput
benchmark. A numerical mismatch or runtime error is retained as a failed
experiment; a zero exit only means metrics were collected, never PASS.

Each microbatch has new, separately allocated `CUDAGraph` objects/pools and
input, RoPE, THD-offset and output buffers; four sets remain live through their
completed backwards. The graph returns only an explicit independent output
buffer, not a cloned arbitrary partition output. Each layer borrows the real
FSDP parameters while unsharded and records object/storage identity, address,
layout and version; those references are discarded before the update. Every
graph has its own output buffer. Native CUDA default RNG, Megatron tracked
RNGs and named module buffers are compared before/after warmup, capture and
replay. This observation cannot detect all Python/TE side effects. The probe
perturbs all other frames and checks the first frame is unchanged and the
perturbed outputs actually change; full-model and long-run checks remain
necessary. Any unrecognized metadata, layer hooks, changed frame boundaries,
parameter ownership failure or output signature fails closed.

After CPU checks, on an exclusively reserved H100 node and only after
coordination, use an immutable commit snapshot and distinct output directories:

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo=/path/to/immutable/snapshot
cd "$repo"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1
export PYTHONPATH="$repo/src:/tmp/qwen4-kickoff-megatron" QWEN35_BENCH_BASE="$b"
py="$b/runtime-recovery-1741/venv/bin/python"
for layers in 1 3; do
  "$py" -m torch.distributed.run --standalone --nproc-per-node=2 \
    tools/vision_forward_graph_p0/real_te_diagnostic.py \
    --config "$repo/configs/run/qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_validate24.toml" \
    --checkpoint "$b/init-recovered/iter_0000000" --updates 3 --layers "$layers" \
    --output "/path/to/new/unique-layers-${layers}-output" || break
done
```

Logs contain per-rank JSONL comparisons of activations, gradients, optimizer
states and graph replay counts. Record peak memory, tracebacks, full logs,
replay counts and all values. Compare baseline-vs-baseline variation, not only
candidate-vs-baseline; do not relax prior failed tests or infer a pass from
similar error magnitudes. Cold signatures and unsupported behavior must never
be silently routed through this diagnostic as though capture succeeded.

CPU tests exercise frame-key validation, storage/alias guards, lease misuse,
and one/three layers of deterministic toy arithmetic under native reentrant
checkpoint, including GA4 gradient accumulation. The toy test performs no
CUDA graph capture and proves nothing about TE or FSDP internals.

## RNG trajectory diagnostic

The first GPU run failed before capture because two ordinary native no-grad
warmup forwards advanced the default CUDA RNG; it did not identify which TE
operator did so. `real_te_rng_diagnostic.py` is a separate experimental
probe. It preserves independent lane snapshots of the CPU RNG, the rank-local
default CUDA RNG, and Megatron's tensor-backed RNG tracker. Extra warmup and
graph capture are logged and rolled back to the logical start state. One
logical candidate replay is then compared with the same logical native forward
in each uncaptured lane. Unsupported tracker representations fail closed.

Every layer's logical forward and checkpoint recompute record hashes of the
observable RNG states, CUDA generator seed and offset, and offset delta; the
delta is the generator's counter change, not a claim about the number of random
values. Outer records compare state after forward and after backward. Both
baseline-vs-baseline and candidate-vs-baseline comparisons are emitted beside
full activation, gradient and Adam-state metrics. A false comparison, missing
record, RNG restore failure, capture error, frame crossing, or nonfinite buffer
is evidence to investigate; no exit status automatically proves correctness.
It does not run the original perturbation probe and it cannot see all TE
internal state, so neither this diagnostic nor CPU tests justify enabling the
training optimization.

On an exclusively reserved idle GPU node, with the environment and immutable
snapshot above, replace the script name with `real_te_rng_diagnostic.py` and
use a new output directory. A one-layer result does not imply 3-layer behavior;
coordinate each GPU run separately. The CPU-only random-layer test runs two
baselines and a simulated extra-warmup candidate over GA4 and three AdamW
updates, checking outputs, input/parameter gradients, state restoration and
optimizer moments; it does not implement or validate a CUDA graph.

## Independent frame and stale-graph diagnostics

`real_te_frame_lifetime_diagnostic.py` is a separate disposable probe based on
the three-lane RNG diagnostic. For each lane/layer/microbatch it perturbs each
real THD frame independently with the same captured starting RNG state. It
records whether all other frame outputs are bitwise identical, whether the
altered frame changes, and whether the RNG transition matches the unperturbed
forward. Any failure stops the probe. The graph candidate copies only its
explicitly specified full-layer output into a fresh owned buffer before the
extra perturbation replays; it never copies unknown partition outputs or
disables lifecycle checks. Extra diagnostic forwards can affect opaque TE
state, which is not fully observable and limits interpretation.

The probe retains each graph handle only to test its invalidation: it advances
an explicitly controlled optimizer-generation clock before updating weights,
then calls the guarded replay entry with invalid arguments both before and
after the update. Both attempts must be rejected before any CUDA launch; the
handle is then discarded. This is a diagnostic ownership protocol, not proof
that arbitrary external optimizers, FSDP storage reuse, graph pools, or streams
are safe in a training process. No caller may bypass the generation clock.
CPU negative tests cover ordinary parameter-version updates, `.data` storage
rebinding, an update that bypasses the Tensor version, and stale replay
rejection before launch. CPU-only frame tests cover independent and coupled
frames; they do not replace the real TE/CUDA perturbation experiment.

Run only after separate GPU coordination, using the same immutable snapshot,
single-layer-first invocation and fresh output directories described above.
