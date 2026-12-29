# H100 CPU AdamW dispatch comparison

Master GPU0, PyTorch `2.12.0a0+0291f960b6.nv26.04.48445190`, 4 CPU threads.
Synthetic 8×64 MiB FP32 gradients, 128 shards, BF16 CUDA weights, FP32 pinned
CPU masters and FP32 moments. Both cases use the same serial bucket executor,
random but identical weights and gradients, 2 warmup + 6 measured updates,
alternating execution order. CPU time is summed process CPU time, not wall time.

| AdamW group dispatch | Median wall/update | Median CPU/update |
| --- | ---: | ---: |
| `fused=None, foreach=None` (CPU single tensor) | 265.00 ms | 1.063 s |
| `fused=True` | 76.35 ms | 0.304 s |

After eight updates, gradients, BF16 weights, moments, and step were bitwise
equal; 38,891 of 134,217,728 FP32 masters differed, maximum absolute difference
1.4901161193847656e-8. All fields met rtol 2e-5 / atol 1e-7. This is a small
synthetic experiment, not proof of long-run numerical equivalence or of a
specific dispatch mode or performance in the GA4 180B run. The overlap
diagnostic preserves the original AdamW group dispatch unchanged.

The raw output is on master at
`/tmp/flash-adamw-overlap-gpu0.eFo9vBnn/dispatch-auto-vs-fused.json`; SHA256
`3659a8d640a46f6e7d0ab81bc38d9e024f7c6d72037e3597049b3ef2d9a2fa21`.
The three-step, two-rank production norm/clip wrapper FSDP test succeeded with
`fused=None, foreach=None`; its master-side log is
`/tmp/flash-adamw-overlap-gpu0.eFo9vBnn/fsdp-guarded-auto.log`, SHA256
`9b09a27d6bd48bdd58662f3000956ae84b4eac18433133d76a3f0d15c8076ddb`.

The separate auto-dispatch overlap microbenchmark ended with SSH status 255
and an empty output file, with no corresponding remote process remaining; it
is not included in the performance results.
