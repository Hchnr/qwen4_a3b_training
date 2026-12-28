# Additional bitwise comparison of initial parameter snapshots

`compare_initial_weights_bitwise.py` is a separate, read-only check for the
**captured initial parameter tensors**. The full parity comparator compares
floating values with zero numerical tolerance for initial weights; that does
not distinguish `+0` from `-0`. This tool compares original dtype bytes after
global-shard alignment, so signed zero and all other bit differences are
detected. Matching nonfinite initial values are rejected as well.

The tool reuses the existing manifest reader: it validates the rank set,
completion markers, stage metadata, dtype and dimensions, every snapshot
binary's length and per-entry SHA-256, and each global tensor's complete,
nonoverlapping DP shard coverage. Parameter names, global shapes, dtypes,
and optimizer metadata must match between runs. Entry order, shard boundaries,
and which rank owns each shard may differ. It requires independently supplied
expected global parameter and element counts. Those counts strengthen omission
detection but are not a separate authoritative list of model parameter names.

It checks both run configurations and their successful integrity/exit status,
does not write into either input tree, and creates a new result file only. It
does not compare inputs, training losses, gradients, optimizer state, later
updates, full-model convergence, or MFU. Continue using the full parity
comparator for those checks; an initial-weights PASS is not an overall PASS.

On the node that owns both completed diagnostic attempts, this example checks
the two observed baseline runs. The expected **640 parameters and
9,409,813,744 elements** must be verified independently from the model/capture
and native train log for the specific checkpoint; do not reuse them blindly for
another model or trainable-parameter configuration. Each observed initial
snapshot is 17.527 GiB: hashing and raw-byte comparison read about 70.1 GiB in
total. It is CPU/I/O intensive and may interfere with other node workloads.

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo=/path/to/immutable-committed-bitwise-snapshot
base=/tmp/qwen35-bf16-PXjBhe
ref="$base/master-24576-mixed-parity-base-a-1229a"
candidate="$base/master-24576-mixed-parity-base-b-1229a"
output="$base/mixed-parity-base-initial-bitwise-1229a.json"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$b/runtime-recovery-1741/venv/bin/python" "$repo/tools/compare_initial_weights_bitwise.py" \
  "$ref/parity" "$candidate/parity" \
  --reference-run "$ref/run" --candidate-run "$candidate/run" \
  --steps 3 --comparison repeat --expected-tensors 640 --expected-elements 9409813744 \
  --out "$output"
```

`PASS` requires every checked byte to match and all captured floating values
to be finite. A numerical or nonfinite mismatch writes a `MISMATCH` result and
exits 1. Invalid provenance, snapshot corruption, missing shards, wrong model
counts, or an existing output file fail closed rather than overwriting data.
For the mixed diagnostic use `--comparison mixed` and its candidate attempt;
the comparison still checks **only the initial state**.
