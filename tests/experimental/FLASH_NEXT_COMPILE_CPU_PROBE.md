# Flash Next compile probe (CPU, experimental)

This is a CPU-only structural experiment on the actual project VL/language and
MTP-shift functions, with toy QSA/vision/PLE/rotary, one simulated batch rank,
and `torch._dynamo.testing.CompileCounter` (FX executes eagerly). It does not
exercise real TE, QSA, router, FSDP, Inductor, GPU or throughput. The
`--vectorized-mtp-shift` mode uses a global in the test harness to represent a
pre-staged mask: the global is deliberately **not** a safe production design.

With physical length 16 and four successive segment geometries `8+8`, `8+8`,
`15+1`, `8+8`, eager and compiled losses, all toy parameter gradients and
pixels gradients matched bitwise in both modes. `dynamic=False/fullgraph=False`
produced the following *new* FX graphs per invocation:

| mode | first geometry | repeat | new geometry | original geometry |
| --- | ---: | ---: | ---: | ---: |
| existing MTP shift | 7 | 0 | 1 | 0 |
| `torch.compiler.disable` around packed validation only | 7 | 0 | 1 | 0 |
| vectorized MTP shift with probe-only pre-staged mask | 7 | 0 | 0 | 0 |

A `TORCH_LOGS=graph_breaks,recompiles` run shows the extra existing-shift graph
is triggered by a `valid_lengths[0]` guard in `mtp.py`. The `.cpu().tolist()`
packed-offset validation breaks the graph on a data-dependent scalar, and
`capture_module_calls` hits unsupported `ContextVar.get`. The toy rotary uses
`SimpleNamespace` and contributes additional setattr breaks, which do not prove
how the real rotary implementation behaves. The eager packed-validation
boundary did not reduce graph counts here and is not proposed as an optimization.

`mtp_shift_vectorized.py` adds an experimental, **unwired** fixed-shape shift
and eager CPU mask builder. Five distinct segment/valid geometries match all
reference outputs and embedding gradients bitwise, and a separate standalone
`dynamic=False/fullgraph=True` mask-tensor test produces one FX graph for all
four test cases. The helper requires a mask generated from the exact validated
batch metadata; arbitrary tensors and raw-pointer mutation must not be trusted.
The separate physical/valid lengths are still used elsewhere, notably QSA, so
this does not solve all recompilation or assert that the full model is static.

Before any opt-in production integration: explicitly bind the mask to the
per-microbatch staged inputs, retain it through checkpoint replay/backward,
verify padding, labels, MTP supervision, independent rank denominators and
invalid/mutated mask failure, run real GPU/TE/FSDP and WORLD16 numeric tests,
check graph breaks and recompiles with actual variable segment/image geometries,
and measure GPU kernel/time/memory and MFU. The vectorized helper performs
additional cats/where operations; there is no evidence yet that it is faster.
No model code imports it and default behavior is unchanged.

Example (controller only; no GPU):

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=src:/share-mixed/project/eai_pwm/home/hcr/tmp/q35-integration-pytest:/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training/outputs/flash-next.bbCEKuZ4/meta/qwen4-kickoff-megatron \
/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python \
tests/experimental/flash_next_compile_probe.py [--eager-packed-validation | --vectorized-mtp-shift]
```

Raw diagnostic artifacts on the controller are `/tmp/flash-next-compile-probe-1230.json`,
`/tmp/flash-next-compile-probe-logs-1230.log`,
`/tmp/flash-next-compile-probe-boundary-1230.json`, and
`/tmp/flash-next-compile-probe-vectorized-1230.json`.
