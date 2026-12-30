# QSA dense teacher key sharing — CPU experiment

This candidate changes only how the auxiliary QSA teacher computes logits in
the `dense_implicit` path. The reference gathers one teacher K row per query
and token, then performs QK. The candidate computes QK against the shared K
prefix and gathers the resulting logits with the **same token indices**. The
existing causal and padding masks, head averaging, KL target, indexer gradients,
MTP final-token exclusion and loss normalization are unchanged. Main attention,
visual inputs, CE, router and Top-10 expert dispatch are not touched.

The isolated model integration has an opt-in mode defaulting off; the mode enters
the run snapshot and existing WORLD pre-wrap identity check. A rank mismatch or
attempt before successful preflight fails closed. **An additional hard guard
blocks model use even after preflight**, because the CPU bitwise gate failed;
there is no environment override. If the gate is resolved in a later code
change, only the actual native dense sentinel with implicit dense enabled may
use the candidate; other selections retain the original implementation. The
standalone loss rejects `teacher_shared_keys=True` in non-dense mode. The change
is not approved for production or checkpoint/resume; no model MFU claim.

## Why investigate

The 2K GA4 log has 13 QSA observations per microbatch, with dense core and
shape-only dense selection. One recorded microbatch has real document lengths
1459 and 542; padding fills the 2048 physical positions. Native config records
24 Q heads, 2 KV heads, head dimension 256, 4 indexer heads of width 128, block
size 4, token budget 2048 and query chunk 64. Main attention records dense core;
the config uses `AttnBackend.auto`, so that observation alone does not identify
the actual TE kernel.

For an illustrative 64-query chunk ending at local position 1411, reference
advanced indexing creates a BF16 K tensor of shape `[64,1411,2,256]` (88.19 MiB),
then converts it to FP32 (176.38 MiB). The proposed prefix K shape is
`[1411,2,256]` (1.38 MiB BF16, 2.76 MiB FP32); it also adds a temporary
`[64,24,1411]` FP32 logits tensor (8.27 MiB) before gathering. These are tensor
shape arithmetic, not measured live peaks: allocation reuse, kernel workspaces,
recomputation, FSDP, query lengths and actual overlap all matter. The new QK
kernel can execute differently or take longer; measure rather than extrapolate.

The same source log records 512 experts, width 2560→640, EP8/ETP1 and 4
microbatches. One source rank/layer records 8192 physical tokens and exactly
81920 Top-10 assignments across those microbatches, with 512 expert counts:
minimum/median/maximum 0/58/3294 and 21 zero-count entries. Counts aggregate
four source microbatches before EP exchange; they are **not per-destination
expert GEMM shapes**. Megatron has optional fused permute/sort routines, but
neither the actual selected kernel nor a fusion speedup follows from this count.
Capture per-microbatch, per-destination sizes before choosing an MoE kernel.

## Correctness and remaining work

Run on CPU:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python tests/unit/test_flash_next_qsa_shared_teacher.py -v
PYTHONPATH=src OMP_NUM_THREADS=1 python tools/experimental/flash_qsa_shared_teacher_cpu_strict_gate.py
OMP_NUM_THREADS=1 python tools/experimental/flash_qsa_shared_teacher_cpu_dot_error.py
```

The tests compare loss, QSA query/key gradients, and detached teacher gradients
across multiple documents, padding, MTP on/off, no-block and budget boundaries.
They cover mock native dense and sparse fallback, activation checkpoint,
remainders, masked slots, repeated/clamped token IDs and WORLD-consistency
failures. The strict gate is deliberately retained as an expected failure in the
suite and exits nonzero when run directly. Seed 601, FP32 CPU, 32-token toy with
MTP and checkpoint: loss differs by 9.5367431640625e-7; Q gradients differ in
121/1024 entries, max 5.960464477539063e-8 and relative L2 5.582073825394218e-8;
K gradients differ in 16/64, max 1.4901161193847656e-7 and relative L2
5.353844301225763e-8. The same differences occur without checkpoint. An independent
diagnostic checks tolerance, but does not change or pass the bitwise gate.
For a synthetic 2048-position case using observed 1459+542+padding geometry,
and separately a shorter synthetic case using the real head dimensions, FP32
and BF16 CPU loss and indexer gradients happened to be bitwise equal. Other small
fixtures use explicitly coded tolerances. A separate FP32 dot diagnostic reports
`2 * gamma_d * sum(abs(q*k))`, with `gamma_d=d*u/(1-d*u)` and `u=2^-24`.
That conditional textbook bound assumes FP32 round-to-nearest, no
underflow/overflow and no reduced-precision multiply; it applies to two dot
reductions only, not the downstream KL, gradients, CUDA or TF32.
CPU results do not prove BF16 CUDA matmul or
full-model gradient equivalence; changed QK contraction may alter TF32/FP32
accumulation and arithmetic ordering on GPU.

For a future allocated GPU, the following same-source synthetic single-GPU
gate checks A/A, B/B and A/B loss and indexer gradients with a **predefined
bitwise threshold**. It exits nonzero before timing if any comparison fails.
An explicitly requested `--benchmark-on-gate-failure` permits exploratory
timing despite failure, labels it accordingly and still exits nonzero. Timings
are merely a synthetic microbenchmark, not correctness approval or model MFU.

```sh
PYTHONPATH=src python tools/experimental/flash_qsa_shared_teacher_gpu_gate.py --length 256
PYTHONPATH=src python tools/experimental/flash_qsa_shared_teacher_gpu_gate.py --length 256 --mtp
```

The MTP command above has not been run. Before a model run, verify true QSA indexer and
MTP gradients, full model outputs and optimizer update, native selection, EP8,
checkpoint replay, CUDA memory peaks and failures against the baseline. Then
use a same-input, unprofiled multi-step 16-rank A/B to measure wall time,
effective token/s and consistently calculated MFU.

## H100 synthetic microbenchmark, 2026-12-30

One isolated GPU, single 1459-token synthetic document, true QSA head dimensions,
no MTP, three warmups and ten alternating-order repetitions. Each comparison ran
A/A and B/B bitwise checks before A/B; all four A/B strict gates failed and each
process exited 1. The test explicitly permitted exploration after that failure.
Timing is synchronized Python QSA teacher/indexer forward plus backward on one
GPU, **not a single kernel or end-to-end training, and not MFU**. Differences
are small relative to this short run and are not a measured training speedup.

| dtype / TF32 | Loss absolute error | Q / K gradient max absolute error | Relative L2 Q / K | Wall median baseline / candidate ms | Peak allocated baseline / candidate MiB |
|---|---:|---:|---:|---:|---:|
| BF16 / on | 0 | 6.10e-5 / 0 | 3.78e-6 / 0 | 24.682 / 24.479 | 542.30 / 130.13 |
| BF16 / off | 1.22e-4 | 1.22e-4 / 1.22e-4 | 1.02e-5 / 4.84e-6 | 24.989 / 25.037 | 542.30 / 130.13 |
| FP32 / on | 0 | 7.44e-5 / 1.81e-4 | 6.05e-5 / 4.36e-5 | 23.110 / 22.907 | 485.52 / 141.45 |
| FP32 / off | 0 | 5.96e-8 / 3.58e-7 | 1.17e-7 / 1.09e-7 | 23.175 / 23.210 | 485.52 / 141.45 |

A separate dispatcher observation (excluded from timed loops) saw 23 teacher K
gathers in the baseline, with largest BF16 output `[64,1411,2,256]` occupying
92,471,296 bytes; it saw no gathers from that K storage in the candidate. This
does not count other allocations or prove full-model memory savings. Comparing
observed and unobserved execution separately for each arm yielded equal loss and
indexer gradients. With FP32 input the same gather shape occupied 184,942,592
bytes. The reported allocator peaks include the synthetic test's live tensors.

Both nodes currently export `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`; clean Python
reports matmul TF32 enabled, matching the default microbenchmark. Existing
training logs do not record this flag, so historical training's actual value
cannot be established from them. The off runs unset that override before Python
startup and set `NVIDIA_TF32_OVERRIDE=0`.

Raw node-local logs, scripts, exit codes and bundles were archived as
`/tmp/qsa-shared-gpu0-experiments-20261230.tar.gz`, SHA-256
`8fbcaa522a2bfe00639f2af20cc622167fd68ab6b9c2d3261c77931c567b97d8`.
