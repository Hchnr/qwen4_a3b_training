# Flash-Next chunked native CE: 4K diagnostic evidence

Candidate source commit `6b2de67` is based directly on `ff943fe` and changes
only three source files. The standalone minimal patch is
`/tmp/flash-next-4k-chunked-ce-6b2de67.patch`, SHA256
`200e29da5c4878eab91d907ec4db5f5add06f0b10e5bcbc73a2aeeb0a8057107`.
Set `QWEN_FLASH_CE_CHUNK_TOKENS=64` to enable it. It is disabled when unset,
restricted to local no-save Flash-Next TP1 diagnostics, and supports first-order
gradients only. It evaluates the existing Megatron CE for every physical
position of both the main and MTP heads; the existing supervision masks,
packing, document boundaries, per-objective denominators and QSA losses remain
unchanged. It retains both BF16 logits and recomputes each native CE chunk in
backward, with a full BF16 logits-gradient allocation. It is a memory/compute
tradeoff, not a fused implementation.

When enabled, the chunk size is included in the existing WORLD pre-wrap
snapshot identity check. Two-process CPU Gloo checks confirm matching values
and the all-disabled baseline are admitted; a missing value or 64/32 mismatch
fails on both ranks. The real 16-rank pre-wrap integration remains untested.

## 4K x 248320 single-GPU native CE

2026-12-30, worker GPU2: H100 80GB HBM3, BF16, one NCCL TP1 rank, PyTorch
2.12.0a0+0291f960b6.nv26.04.48445190 and pinned Megatron CE. Independent fresh
processes ran baseline, candidate, candidate, baseline; all used the same
random seed, inputs, labels and nonzero upstream gradient at all 4096 positions.
The baseline and candidate initial allocated bytes were both 2,034,302,976.
The actual forward/backward allocator peaks include the full BF16 gradient and
all temporary chunks:

| Variant | Peak allocated | CE forward + backward seconds |
| --- | ---: | ---: |
| Baseline, two repeats | 8,137,085,952 B (7.578 GiB) | 0.16085 / 0.16165 |
| Chunk64, two repeats | 4,195,715,584 B (3.908 GiB) | 0.22657 / 0.23331 |

The candidate peak was 3.671 GiB lower, 48.44% of the baseline peak, in this
single-CE test. These times are isolated CE timings, not training step time.
Both runs within each variant produced identical complete-input, label, loss
and gradient SHA256; all variants shared input and label hashes, and the input
logits hash did not change after native CE. Baseline and candidate hashes for
loss and gradients differed. A separate same-input/same-upstream-gradient
comparison inspected every value, with no nonfinite values:

| Quantity | Different / total | Max / mean absolute difference | Relative L2 |
| --- | ---: | ---: | ---: |
| Per-position FP32 loss | 152 / 4096 | 9.5367e-7 / 3.5390e-8 | 1.4152e-8 |
| Full BF16 logits gradient | 7378 / 1,017,118,720 | 9.5367e-7 / 2.0380e-13 | 5.7601e-8 |

Loss max/mean relative difference was 8.9492e-8 / 2.7528e-9. Gradient max
relative difference was 0.0078125 with denominator floor 1e-12; relative mean
was 4.0083e-8. These results show small numerical drift, not bitwise equivalence.

The input/logit/label and whole-gradient hashes, original allocator data, raw
logs and timing are preserved on worker in
`/tmp/flash-chunked-ce-fullshape-gate-1230/`; seven captured JSON records are
also in `/tmp/flash-next-4k-ce-evidence-6b2de67/`. The evidence is ephemeral
node-local/controller storage. Relevant record SHA256:

```text
72fa0e94eaff46f91fbb851bdec23dc7d3b41f6c97012f3e2b2efcdc4eab803a  baseline1.json
9805898cce387626aa8993f9d2323bfae5d61d010a86193e96e6fc2dec026cc7  baseline2.json
37d562c8e6397084a08f0209bb5ca184a661a4dbb00b7c532ac6c82d2dd0ff51  candidate1.json
ccffe230ba20669660338e14499da2ebf9f95131222b50c4bdece127bb5e4999  candidate2.json
8c239eb608a9237c05ffd8d30f0e098aae94d5a2b82b1cca861c43e5c2957e3f  compare.json
```

`flash_chunked_ce_fullshape_gpu.py` generates each separate process result;
`flash_chunked_ce_fullshape_compare.py` uses the same CUDA logits and upstream
gradient for elementwise comparison, copying the reference gradient to CPU.
Both are in this directory. The source module's SHA256 in the tested worker
snapshot and candidate commit matched:
`347da2dfa3032c9d6af1b88421f9ba99c02e59ef86fd078641a523b0fe5b6ca0`.

## Other validation and limits

`test_flash_next_chunked_ce.py` passed 8 CPU tests including both heads, shared
weight gradients, padding, packed MTP masks, QSA counts and disabled defaults.
`test_flash_chunked_native_gloo.py` passed two CPU ranks, each a pinned Megatron
TP1 group, for chunk sizes 1/3/12 with exact loss and logits-gradient equality;
BF16 input was unmodified. `flash_chunked_ce_fsdp_gpu_gate.py` passed two GPUs
with NCCL and PyTorch FSDP2 at S512/V65536/chunk64: main/MTP per-position losses,
input gradients and shared-head gradients matched exactly on both ranks.
Its two variants had unequal starting allocated memory and thus its reported
peak difference is not a controlled memory comparison.

The two-GPU test used PyTorch FSDP2, not the production Megatron FSDP v2. The
single-GPU test has no head projection, second simultaneous head, 180B model,
CPU optimizer, expert parallelism or vision path. Neither test proves 4K
end-to-end capacity, stability, optimizer equivalence, throughput or MFU. A
16-GPU run can only be exploratory until those paths and actual gradient and
failure checks are complete. The existing 4K baseline and safety monitors are
not modified by this candidate.
