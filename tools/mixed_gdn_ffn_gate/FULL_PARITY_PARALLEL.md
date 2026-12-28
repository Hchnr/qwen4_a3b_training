# Parallel full-model parity audit

`tools/compare_full_model_parity_parallel.py` is an independent, CPU-only audit.
It calls the existing `_index` for every stage and both runs in this invocation,
so the original rank, completion, manifest, per-entry SHA-256, binary length,
metadata and whole-tensor shard coverage checks still apply. It then calls the
original `_compare_tensor` for every tensor with the same numerical tolerances
and BF16 + int16 FP32 master reconstruction. It calls the original run-config
and trace checks. It does not consume another comparator's output or overwrite
one. Snapshot files must be regular files and remain unchanged during the
comparison; hashes and identity checks do not make concurrently mutated inputs
safe, so run only on closed immutable snapshots.

Additionally it checks the original bytes of every initial parameter, including
signed zero, and rejects nonfinite initial values. Initial parameter counts are
independently specified to strengthen omission detection. The numeric
`tensors` records match the original comparator; `initial_bitwise` records the
additional raw-byte results. A bitwise mismatch makes overall `status`
`MISMATCH` even if numeric equality would pass. This is intentionally stricter
than the original numeric-only test.

The CLI permits at most seven worker processes plus a coordinator; environment
settings limit each process to one BLAS/OpenMP thread. It is both CPU and I/O
intensive; lower `--workers` when training or another comparator is active.
Every input is rehashed, and numeric comparison reads it again; extra initial
byte checks and reconstructed FP32 master reads add further I/O. Parallelism
is not guaranteed to speed up a storage-bound workload. Do not start another
full audit while the existing one runs unless its I/O cost is acceptable.

Run from an immutable checkout containing this tool and both imported tools,
on the node holding both completed runs. Supply the same numerical and loss
tolerances approved for the serial audit, rather than the example placeholders.
The expected model counts below were independently checked against the specific
Qwen3.5-9B snapshot and native parameter count; revalidate for other models.

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo=/path/to/immutable-committed-parity-checkout
ref=/path/to/complete/reference-attempt
candidate=/path/to/complete/candidate-attempt
output=/path/to/new-result.json
"$b/runtime-recovery-1741/venv/bin/python" "$repo/tools/compare_full_model_parity_parallel.py" \
  "$ref/parity" "$candidate/parity" --reference-run "$ref/run" --candidate-run "$candidate/run" \
  --steps 3 --comparison repeat --expected-tensors 640 --expected-elements 9409813744 \
  --atol "$AUDIT_ATOL" --rtol "$AUDIT_RTOL" \
  --loss-atol "$AUDIT_LOSS_ATOL" --loss-rtol "$AUDIT_LOSS_RTOL" \
  --workers 4 --out "$output"
```

Use `--comparison mixed` for the diagnostic mixed configuration; an output file
is exclusively created and an existing one is never overwritten. `PASS`
requires verified provenance, trace, every numeric tensor and all initial bytes;
a mismatch writes `MISMATCH` and exits 1. Invalid inputs, incomplete snapshot,
count errors, nonfinite trace fields or corruption fail closed with an error.
