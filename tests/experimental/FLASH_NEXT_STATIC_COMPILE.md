# Experimental Flash-Next static compile option

Setting `train.compile = true` and `train.flash_compile_static = true` on a
fixed-length Flash-Next configuration requests `dynamic=False` for the existing
language-model `torch.compile` call. The default remains disabled. Vision is
compiled only if the separate existing `compile_vision` setting is enabled.
`fullgraph` remains false, so this option is not evidence of complete graph
capture or a guarantee that packed, image or document metadata are static.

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
