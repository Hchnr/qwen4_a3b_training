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
