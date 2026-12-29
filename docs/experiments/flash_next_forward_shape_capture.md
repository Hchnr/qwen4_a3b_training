# Experimental sampled vision and head call shapes

When `QWEN_FLASH_MFU_INTERVAL` samples a step, the project VL forward installs
temporary forward hooks around the **actual module calls** to vision
`patch_embed` and `merger`, and around each use of the shared `output_layer`.
The records carry `vision_patch`, `vision_merger`, `lm_head`, or `mtp_head`
path labels, microbatch index, input/output tensor shapes and grad mode. Head
row count is derived from the observed module input shape; loss tensor shapes
are never used. These are module-call shapes, not verified GEMM/kernel work.

The hooks are installed only in the sampled model forward and removed before
backward. Therefore checkpoint replay outside this scope is not observed:
`recompute` is always `unknown`. In particular, no-grad on the first pass of a
reentrant checkpoint is not evidence of replay. Missing modules, unsupported
outputs or missing calls are not turned into zeros; observation errors are
recorded and the MFU result remains `INCOMPLETE`. The current collector does
not construct complete executed-geometry records or acceptance-ready MFU.
Hooks accept observations only for their original audit, nested capture scope
and thread, so a different thread or nested scope cannot reuse the label.
Same-module reentrant calls within one scope are rejected as ambiguous and
produce an observation error, not a count; a subsequent independent call can
still be observed. If two requested attributes resolve to the same module,
neither alias is counted and both are reported as `AliasedModule`. Repeated
labels on distinct modules are also rejected as `AmbiguousLabel`. The collector assumes the desired
module call itself runs on the installing thread; calls delegated to another
thread are deliberately unobserved and must be treated as missing.

Disabled sampling installs no module hooks or tensor operations, but the code
still enters small Python/ContextVar context managers. Enabling sampling adds
Python hooks and may change compiler guards or timing; neither default-mode
`torch.compile` behavior nor sampled overhead has been verified. Hooks inspect
shape metadata without device copies or new autograd edges. This does not
validate CUDA graph replay, distributed FSDP hook ordering, or real 180B.

An isolated local CPU harness exercises a tiny **actual project VL/language
forward** with substitute external Megatron APIs and tiny modules, comparing
sampled versus unsampled outputs and all gradients bitwise. It also checks
forward exceptions remove hooks, missing paths remain incomplete, shared head
labels differ, and reentrant checkpoint grad mode is not misclassified. These
include cross-thread copied contexts, nested scopes, and same-module recursion;
they are dependency-stub tests, not real pinned-Megatron or GPU/FSDP validation.
The local harness and output are `/tmp/flash-next-qsa-shapes-host.wOFqmZVJ/run.py`
and `final5.log`; this is a small custom runner, not a pytest invocation.
