# Three-layer single-graph checkpoint feasibility diagnostic

This is an isolated experiment, disabled in every training configuration. It
is not a performance benchmark, production implementation, or numerical
PASS gate. It tests one CUDA graph containing three contiguous native TE vision
layer forwards on a disposable model, with native FSDP2, four independently
owned microbatch graph pools, and native reentrant checkpoint backward. It uses
two uncaptured baselines plus a graph candidate, two ranks, three FP32-master
and FP32-moment Adam updates, actual THD frame boundaries, and synthetic
activations. It does not cover the full VLM or 27-layer graph.

Before capture, a native no-grad dry run records every layer's RNG entry and
exit state and explicit output. Warmup and capture states are restored before
the graph's logical replay. Group replay must end at exactly the dry-run final
observable RNG state and must produce all three dry-run boundary outputs
bitwise. Its internal per-layer RNG states cannot be observed from the host;
the candidate's logged logical per-layer RNG transition comes from the native
dry-run, not from inspecting intermediate graph state. After the grouped replay,
the diagnostic restores each recorded boundary RNG state as the original three
reentrant checkpoint calls are created. Each checkpoint receives the
corresponding declared, independent output buffer, and recomputes the native
layer with gradients. Checkpoint boundary input mutation and known input/output
and parameter aliasing are guarded; unexpected shapes, aliases, metadata,
buffers, parameter versions or RNG states fail closed.

The candidate emits one intended logical replay per microbatch plus additional
replays for frame perturbations and restoring the original explicit output
buffers. Each frame is perturbed independently at the same starting RNG, and
every checkpoint boundary must preserve all other frame outputs bitwise.
Two native baselines receive their own per-layer frame perturbations. The
diagnostic compares all per-microbatch outputs/input and parameter gradients,
and each update's FP32 master, Adam moments and BF16 weights. Old group handles
are rejected at the guarded replay entry before CUDA launch on either side of
the optimizer update. The controlled epoch clock cannot detect external
optimizers bypassing it. `complete_metrics_only` says collection completed; it
does not decide numerical equivalence.

Additional native dry-runs and graph replays, and the early execution of layers
1 and 2, may affect opaque TE or Python state that cannot be observed here.
Native layer-call and FSDP hook behavior are only partially covered by local
guards. An initial success is not evidence for production enablement, hidden
state equivalence, untested frame layouts, longer training, or full-model
correctness. Preserve any failure and stop if complete A/B evidence is absent.

The CPU tests include a stochastic reentrant-checkpoint negative control: a
naive group leaves outputs identical but gives wrong gradients when it does
not restore per-layer RNG boundaries. A boundary-restored CPU emulation checks
GA4, three AdamW updates, all input/parameter gradients and moments against two
baselines; it performs no CUDA capture and proves nothing about TE/FSDP.

After separately coordinating an exclusive two-H100 node and recording the
fixed commit and NFS overlap, use the environment in `README.md` with:

```bash
"$py" -m torch.distributed.run --standalone --nproc-per-node=2 \
  tools/vision_forward_graph_p0/real_te_grouped_diagnostic.py \
  --config "$repo/configs/run/qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_validate24.toml" \
  --checkpoint "$b/init-recovered/iter_0000000" --layers 3 --updates 3 \
  --output /path/to/new/unique-output
```
