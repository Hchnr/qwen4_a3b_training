# Experimental FlashQLA replay state

This is a default-off, unvalidated numerical experiment; do not use it in a
training or performance recipe before its numerical gates pass. Set
`QWEN35_EXPERIMENT_FLASHQLA_REPLAY_H=1` only inside an explicitly isolated gate.
The switch applies only while the native GDN `_core` executes *and* Megatron
marks activation recomputation. All normal forward passes and all non-GDN-core
FlashQLA calls retain the original implementation. SM90, the pinned FlashQLA
source, packed THD BF16/FP32 Qwen3.5 shapes, and CP1 with no initial/final state
are required. Each autograd node owns its own state; no global tensor cache is
used. Failed source, layout, or CP checks raise an error.

The pinned fused forward writes each document's BF16 pre-chunk state; native
backward independently regenerates the same mathematical state using prepare_h.
Their update kernels have different GEMM forms/rounding, so *no bitwise or
numerical equivalence is assumed*. The proposed replacement uses the replay
forward state only for the matching backward. The new forward uses the same
q/k/v/g/beta, KKT matrix, scale, offsets and layout; the experiment bypasses
prepare_h, preserves the grouped q/k reduction and gate reverse-cumsum. The
pinned no-CP preprocess functions are identity operations. The gate compares
forward h with native backward h and checks output and complete input gradients,
including irregular document boundaries, different live microbatches in reverse
order, reentrant autograd and document isolation. It currently demands exact
equality, consistent with the existing FSDP gate. A failure is a failed gate;
do not replace exact comparisons with an arbitrary tolerance.

Existing rank 0–7 traces for the 16,128-token run have 260–267 chunks per
rank. The saved state is `[1, chunks, 32, 128, 128]` BF16, or 260–267 MiB
per live replayed layer and microbatch; overlapping autograd lifetimes can
multiply that. The old forward implementation itself already allocates an
unwritten temporary h even when `output_h=False`, and native backward allocates
its own h, so actual incremental *peak* memory requires GPU measurement. A
19-layer/GA4 step writes roughly 19.3–19.8 GiB of replay h, before considering
other traffic. These are size estimates, not measured allocations.

To run the independent single-H100 gate, after restoring the normal pinned
Python/Megatron/FlashQLA runtime and installing pytest into an isolated test
environment, set `QWEN35_FLASHQLA_REPLAY_H_GPU_GATE=1`, ensure one idle H100,
and run `pytest -q tests/contract/test_qwen35_flashqla_replay_h.py`. The five
GPU cases are independently reported; their tensors are synthetic but use actual
THD layouts and production head dimensions, not a full real-data training run.
Record exact errors rather than turning failures into passes.

The separate two-H100 multi-step FSDP2 gate uses the existing native mixed GDN
and FFN contract test, with `QWEN35_MIXED_GDN_FFN_CUDA_GATE=1` and
`QWEN35_FLASHQLA_REPLAY_H_FSDP_GATE=1`, launched via `torchrun --nproc-per-node=2`
with only idle, dedicated GPUs. The candidate executes GA4 for three AdamW
updates and asserts two replay-h calls per microbatch; the reference uses native
FlashQLA. Outputs, input and parameter gradients, and updated master parameters
are compared under the original strict test. This gate has two real GDN layers,
two real FFN layers and synthetic packed input; it is not a complete 16K model,
real-data, peak-memory or convergence test. Follow it with the actual 16K
recipe's data, loss/parameter and per-rank peak-memory audit before considering
a timed benchmark. Both GPU gates are opt-in and were not run during preparation.
