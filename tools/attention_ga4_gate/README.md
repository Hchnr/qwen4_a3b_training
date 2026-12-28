# Real-shape attention replay diagnostics

The default gate retains strict finite, zero-tolerance comparisons. It uses
three independent native TE attention layers (two full-checkpoint baselines
and a selective-replay candidate), a 2-rank FSDP mesh, four microbatches and
three TE AdamW updates with GPU FP32 moments and exact BF16 master low words.
THD segment boundaries are taken from the best-run execution mapping, not the
original data-owner ordering. Hidden inputs and rotary angles are synthesized;
this is not a full-model or vision-tower equivalence test. The test runs eager
attention with the fused language RoPE dispatch; full compiled training needs
its own correctness check.

With `QWEN35_ATTN_METRICS_ONLY=1`, finite differences are recorded instead of
stopping the diagnostic early. Missing gradients, nonfinite values, invalid
tensor shapes or dtypes, and failed document isolation remain hard failures.
Every per-rank `ATTN_METRIC` JSON line records the comparison name, dtype,
shape, element count, unequal numerical values and unequal bit patterns.
For finite floating-point tensors it additionally records max absolute error
and relative L2 norm (FP32 accumulation; a nonzero error against zero norm is
reported as null). BF16 tensors additionally record maximum numerical ULP
distance, with +0 and -0 treated as the same numerical value. Int16 master
low words are bit encodings and are reported only as unequal bit counts.

The first baseline is the comparison reference; baseline B provides an
independent repeated-native measurement on the same input and weights. Logs
contain every microbatch's output, input gradient and parameter-gradient
comparison, then prepared FP32 gradient, BF16 parameter, master low word and
both optimizer moments after each update. The FP32 master is also reconstructed
from TE's BF16 high word and signed int16 low word before error metrics.
Statistics are per rank, not a
cross-rank average. Nonzero differences are recorded without assuming that
they are acceptable. The metrics-only run intentionally exits nonzero even if
it finishes all updates; require `ATTN_METRICS_ONLY_COMPLETE` from both ranks
to distinguish completed sampling from early failure. This is not a PASS and
must not be used to release a performance benchmark by itself.

Optional `QWEN35_ATTN_BOUNDARY_DIAGNOSTIC=1` captures forward/backward QKV,
Q/K norm, SDPA and output projection tensors for one selected microbatch;
`QWEN35_ATTN_CAPTURE_MICRO` defaults to 4. The additional clones change memory
and scheduling: failure to reproduce a prior mismatch under capture does not
establish equivalence. The full torchrun output is the raw metrics record.

`QWEN35_ATTN_SEED` selects the generated hidden-state and output-gradient
seed (default 84711, plus rank, step and microbatch offsets); both baselines
and the selective lane always consume identical generated inputs. Record the
seed in the runner log and do not mix aggregate results from different seeds.
