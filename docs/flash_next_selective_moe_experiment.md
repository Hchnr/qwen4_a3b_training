# Flash-Next selective MoE replay: experimental only

The present BF16 recipe replays 47 non-PLE trunk layers in full. This candidate
leaves all but exactly one or four explicitly selected trunk layers unchanged.
On those layers it replaces the full-layer replay with the pinned Megatron
MoELayer's own route/dispatch/experts/combine checkpoint. QSA attention and its
explicit scalar KL output remain outside the MoE checkpoint. PLE, MTP and vision
configuration are unchanged. Saving attention/GDN replay may save work but keeps
their activations alive; available GPU headroom and throughput are not measured.

The API is intentionally **not connected to the training entrypoint**. A future
diagnostic must call `install_selective_moe` after the existing replay setup and
before FSDP wrapping. Both `mode=full` and `mode=moe` require the same explicit
indices. All 16 ranks preflight and collectively commit or roll back. The call
returns the rank and actual full/QSA/selected layer mapping; a caller can append
per-rank allocator counters at chosen boundaries using `record_memory`. These
functions are experimental and are not checkpoint/resume support.

Pinned Megatron's FSDP collector returns early for non-block modules with a full
recompute config. Merely setting `moe_layer_recompute` would therefore hide the
internal MoE replay. The experiment gives selected MoE modules a private shallow
config copy set to selective/moe; from source inspection, the collector should
then mark the owning unit as partially replayed for backward unshard, while
routed experts remain separate nested units. We executed the pinned collector's
Python implementation against synthetic module types: the selected layer was
marked partially recomputed, its expert remained a nested unit, and the other
layer was unchanged. Source SHA-256 was
`c90c6e462cbdefcef4b0ff95df0c8f7b902e0b5af7222edc18bba2625a599917`.
This does not exercise real model types, FSDP scheduling, EP8 or CUDA.

## CPU result and unchanged strict gate

The original gate requires bitwise equal values, gradients, AdamW state and RNG.
It **fails** for one and four selected layers on the seeded FP32 synthetic test.
The test suite records those as two expected failures; the commands below run
the unchanged strict gate directly and exit nonzero on the first mismatch:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python tools/experimental/flash_selective_moe_cpu_strict_gate.py one
PYTHONPATH=src OMP_NUM_THREADS=1 python tools/experimental/flash_selective_moe_cpu_strict_gate.py four
PYTHONPATH=src OMP_NUM_THREADS=1 python tests/unit/test_flash_next_selective_moe_experiment.py -v
PYTHONPATH=src OMP_NUM_THREADS=1 python tools/experimental/flash_selective_moe_cpu_diagnose.py
python tools/experimental/flash_selective_moe_collector_cpu.py /path/to/megatron/core/distributed/fsdp/fsdp_unit_collector.py
```

The CPU toy uses 12 synthetic experts with top-10 choices, QSA-like auxiliary
loss, trainable visual and MTP projections, GA4 and seeded random operations.
It is not the Flash-Next model, real QSA/EP8, BF16, GPU or distributed FSDP.
The independent dispatcher diagnostic observes a differing `aten.add.Tensor`
in attention gradient accumulation: one element differs by 3.814697265625e-6;
the numerical operand matches are consistent with a different floating-point
addition association. Equal numerical values can match several expressions, so
this does not uniquely establish operand provenance. Dispatcher tracing preserved
the recorded outputs and parameter gradients relative to the same toy with its
attention hook but without dispatcher tracing; instrumentation can itself alter
execution, so this result does not establish the actual model's behavior.

Before any GPU performance trial: investigate and resolve or explicitly assess
the strict gate failure; exercise the real model types and FSDP reshard schedule;
run real EP8/EDP2, GDN and QSA KL gradient/RNG comparisons for one and
four layers including vision and MTP; measure rankwise peak memory and allocator
retries. No GPU speed, MFU, or real-model numerical claim is made here.
