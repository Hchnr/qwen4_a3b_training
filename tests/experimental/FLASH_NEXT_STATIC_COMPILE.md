# Experimental Flash-Next static compile option

Setting `train.compile = true` and `train.flash_compile_static = true` on a
fixed-length Flash-Next configuration requests `dynamic=False` for the existing
language-model `torch.compile` call. The default remains disabled. Vision is
compiled only if the separate existing `compile_vision` setting is enabled.
`fullgraph` remains false, so this option is not evidence of complete graph
capture or a guarantee that packed, image or document metadata are static.

The paired `flash_next_16gpu_native4k_ga1_shortcut_static_diagnostic.toml`
extends the currently tested 4K shortcut recipe: only `compile`,
`flash_compile_static` and `flash_compile_eager_chunked_ce` change in the
resolved settings. The final option is a separate, default-off explicit eager
boundary around `chunked_native_ce`; it changes neither labels nor the native
CE/autograd algorithm. The enclosing language model still requests Inductor
`dynamic=False`, `fullgraph=False`, with vision left eager. The boundary makes
the CE graph break explicit rather than claiming all heads are compiled.

CPU-only evidence on the pinned `chunked_ce.py` and the pinned native Megatron
CE with WORLD1/Gloo: a toy BF16 dual head, S=64, V=64 and chunk=8, tested three
different masks with fixed tensor shapes. Dynamo `CompileCounter` returned eager
FX; native tracing yielded three graphs on the first call, and an explicit CE
boundary yielded two, with no new graphs on the other calls. Outputs, both
input gradients and shared-head gradients matched each run's eager reference
bitwise. Native tracing broke at the custom backward's `requires_grad_` call;
the explicit boundary instead reports an intentional CE graph break. This is
not Inductor, CUDA, real QSA/visual/EP, actual 4K shape, Megatron FSDP v2, or
performance evidence; fewer toy FX graphs do not prove a throughput benefit.
Real sample geometry, audit hooks, output-head recompilation, CUDA allocations,
and CUDA/FSDP checkpoint replay remain unverified. Inductor may increase peak
GPU memory; the current 4K diagnosis has less than 1 GiB sampled headroom, so
do not run a 16-GPU 4K compile attempt before a suitable full-model memory plan
and isolated two-GPU FSDP/QSA/CE numerical tests are complete.

Both CPU probes below run only with CUDA disabled. `--native-megatron`
requires the pinned Megatron checkout on PYTHONPATH:

```sh
python tests/experimental/flash_next_ce_compile_probe.py --chunk-rows 8 --native-megatron
python tests/experimental/flash_next_ce_compile_probe.py --chunk-rows 8 --native-megatron --eager-ce-boundary
```

Before a real performance run, validate forward and gradients on a GPU tiny
Flash-Next model with Megatron FSDP v2, QSA, MTP, vision and frozen table. On
identical real data compare multiple steps with eager mode, including every loss,
representative gradients/parameter updates and finite status. Record Dynamo
graph breaks, graph/recompile counts and compile time for varied packed segment
lengths and image grids. Warm up until compilation and shapes stabilize, then
compare useful-token throughput/MFU, per-rank memory and allocation retries;
include compilation in separately reported cold-start timing. Do not claim a
speedup or complete static graph until those checks actually pass. Preserve a
fresh snapshot/proof and an unchanged eager fallback.
