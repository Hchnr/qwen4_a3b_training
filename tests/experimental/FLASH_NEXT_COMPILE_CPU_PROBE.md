# Flash Next compile probe (CPU, experimental)

This is a CPU-only structural experiment on the actual project VL/language and
MTP-shift functions, with toy QSA/vision/PLE/rotary, one simulated batch rank,
and `torch._dynamo.testing.CompileCounter` (FX executes eagerly). It does not
exercise real TE, QSA, router, FSDP, Inductor, GPU or throughput. The
`--vectorized-mtp-shift` mode now uses the candidate's per-batch prepared mask;
an earlier exploratory measurement used a test-only global, which was removed.

With physical length 16, torch checkpoint stand-ins on two trunk layers and
the MTP layer, and four successive segment geometries `8+8`, `8+8`,
`15+1`, `8+8`, eager and compiled losses, all toy parameter gradients and
pixels gradients matched bitwise in both modes. `dynamic=False/fullgraph=False`
produced the following *new* FX graphs per invocation:

| mode | first geometry | repeat | new geometry | original geometry |
| --- | ---: | ---: | ---: | ---: |
| existing MTP shift | 7 | 0 | 1 | 0 |
| `torch.compiler.disable` around packed validation only (earlier probe without MTP replay) | 7 | 0 | 1 | 0 |
| vectorized MTP shift with per-batch prepared mask | 7 | 0 | 0 | 0 |

A `TORCH_LOGS=graph_breaks,recompiles` run shows the extra existing-shift graph
is triggered by a `valid_lengths[0]` guard in `mtp.py`. The `.cpu().tolist()`
packed-offset validation breaks the graph on a data-dependent scalar, and
`capture_module_calls` hits unsupported `ContextVar.get`. The toy rotary uses
`SimpleNamespace` and contributes additional setattr breaks, which do not prove
how the real rotary implementation behaves. The eager packed-validation
boundary did not reduce graph counts here and is not proposed as an optimization.

`mtp_shift_vectorized.py` adds an experimental fixed-shape shift and an eager
CPU mask builder. The `flash_mtp_mask_shift` setting defaults to false and is
fingerprinted when enabled. The opt-in forward-step builds each mask from the
same batch physical and valid segments, then passes it through VL into the
language forward. Outer eager VL validation binds geometry, tensor identity,
storage pointer, device, dtype and version before passing the raw tensor into
the compiled language. Ordinary in-place mutation is rejected; PyTorch version
counters cannot detect mutation through `.data` or external raw pointers. Those
aliases are unsupported and must not be introduced. The autograd graph retains
the mask and detects ordinary in-place mutation after forward.

Five distinct segment/valid geometries match all
reference outputs and embedding gradients bitwise, and a separate standalone
`dynamic=False/fullgraph=True` mask-tensor test produces one FX graph for all
four test cases. The helper requires a mask generated from the exact validated
batch metadata; arbitrary tensors and raw-pointer mutation must not be trusted.
The separate physical/valid lengths are still used elsewhere, notably QSA, so
this does not solve all recompilation or assert that the full model is static.

Four real Action58 rank-0 batches, with physical nonpadding lengths 649–1957
and multiple padding segments, passed exact CPU shift/label/supervision-mask
and embedding-gradient checks. Distributed identity gather was stubbed; this
does not represent a WORLD16 test or full-dataset coverage. Pinned CPU toy
VL/language/MTP forward-step losses and parameter/pixel gradients match.

Before using the opt-in path in training: verify the mask's actual lifecycle
through CUDA streams, checkpoint replay/backward and FSDP wrappers; test
independent rank denominators and invalid/mutated masks, run real GPU/TE/FSDP
and WORLD16 numeric tests,
check graph breaks and recompiles with actual variable segment/image geometries,
and measure GPU kernel/time/memory and MFU. The vectorized helper performs
additional cats/where operations; there is no evidence yet that it is faster.
Default behavior is unchanged; no GPU speedup or full static graph is claimed.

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
`/tmp/flash-next-compile-probe-vectorized-1230.json`,
`/tmp/flash-next-compile-probe-integrated-final-1230.json`, and
`/tmp/flash-next-mtp-real-batch-1230.json`,
`/tmp/flash-next-compile-probe-replay-baseline.json`, and
`/tmp/flash-next-compile-probe-replay-mask.json`.
