# Preregistered paired-pack screening (diagnostics only)

This is a conservative engineering screen, **not a theorem, a production permission, or a convergence test**. It is scoped to the `3b15103` capture protocol for Qwen3.5 BF16/FSDP2 DP8, fresh full-model initialization and three updates. The reference uses GBS32, four original 16,128-token logical packs per rank, MBS1 / physical GA4. The candidate must preserve the same four original packs and GBS32 while using `pair_fixed_packs=true`, MBS2 / physical GA2. The model executes two concatenated THD sequences of 32,256 positions, not conventional `[2,16128]` batches. The comparison is keyed by **original rank, step and slot**, never by physical call.

For every rank and original slot, the tool checks the input/label/mask/pixel hashes and route recorded by the original trace, and exact captured token IDs, labels, loss masks, positions, image grids and original physical/logical THD boundaries. It compares all captured full-vocabulary CE rows and every native vision output. The trace requires all 96 slots, nonempty vision work, a complete rank/microbatch permutation and at least two distinct supervised-token counts per update. It checks the physical GA4/GA2 call count and all logged FSDP vision-unit `reduce_grads`/`reshard_after_backward` flags. These are hook observations, **not an NCCL collective trace**. Raw checksum-validated shards cover every initial weight, reduced gradient, BF16 weight, FP32 Adam moment and reconstructed FP32 master parameter; signed int16 master remainders use the corresponding BF16 high bits. Run configs, source hashes and runtime packages must satisfy the unmodified paired comparator, and both diagnostic runs need exit 0 and integrity PASS. Exact input hashes and captures do not replace the separate cross-document isolation gate.

The **exact immutable policy is in `POLICY`**. Calibration uses A and B only. Each global tensor, each pack output and step gets limits derived from their A/B differences, capped by independently fixed 1% relative RMS and 10% relative maximum with fixed absolute floors. The latter means 10% of the *whole tensor's RMS*, plus eight absolute floors; it is not 10% per element. A BF16 floor is 2^-8 times the tensor RMS, not an elementwise ULP. FP32 uses 2^-16 and both have 1e-12 absolute floor. Weights and masters in step 2/3 additionally must differ by no more than 1% of the reference update RMS, with the same floor. Initial weights, step-1 BF16 weights and step-1 reconstructed masters must agree exactly between runs. Step 1 must have zero LR and the reference BF16 weights must equal captured initial weights.

**Master limitation:** the capture does not include pre-step-1 FP32 master bits. The screen uses the reconstructed post-step-1 master as the initial master for later update comparisons, conditional on zero LR and exact pairwise step-1 masters. It cannot independently prove that no change happened to the uncaptured pre-step-1 master.

A/B must first satisfy every hard cap, or calibration is `INCONCLUSIVE`. Frozen thresholds and all baseline metrics are written with hashes of input manifests, pack captures, traces, run configuration, policy and comparator code. Holdout C is never passed into calibration. If calibration is valid, C is independently compared to A and B against the frozen thresholds; any failure is `INCONCLUSIVE`. Only a `VALIDATED` holdout permits comparison of the candidate against A; any threshold failure is `MISMATCH`. `SCREEN_PASS` means only this screen passed. No command computes or changes limits from C or candidate data. Fresh files are always created exclusively; errors produce an `INCONCLUSIVE` artifact without replacing any existing file. Do not choose or relax a policy after seeing these results.

Each comparison streams all files, verifies payload checksums, compares every global shard and reconstructs masters; it is CPU and I/O intensive. Reference 3-step snapshots each contain approximately 438 GiB raw parameter/optimizer data plus 3.57 GiB pack captures. Rough logical reads are ~2 TiB per pair (verification, comparing both sides, master reconstruction and update reference), plus pack data; page cache changes physical reads. Calibration runs one pair; holdout two; candidate one: roughly 8 TiB in total. Duration depends on node storage, memory, CPU and competing workloads; the earlier original 24K A/B comparison took around an hour on an active node. Never overlap with performance measurement. Artifacts are comparatively small JSON files; the input captures remain unchanged. Expect and preserve `INCONCLUSIVE` if hard caps do not contain natural baseline variation; do not relax thresholds because of a failure.

Example on the worker that owns the raw `/tmp` snapshots. Set paths explicitly; use unique artifact names. Run sequentially and inspect each output status, proceeding only when it is respectively `CALIBRATED` then `VALIDATED`. Commands never overwrite artifacts.

```bash
repo=/path/to/isolated/worktree
py=/path/to/venv/bin/python
base=/tmp/qwen35-bf16-PXjBhe
A="$base/worker-pair-baseline-3b15103-1229a-a"
B="$base/worker-pair-baseline-3b15103-1229a-b"
C="$base/worker-pair-baseline-C-UNIQUE"
D="$base/worker-pair-candidate-UNIQUE"
tool="$repo/tools/full_model_parity_policy/policy.py"

CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$tool" calibrate \
  --reference "$A/parity" --reference-run "$A/run" --baseline "$B/parity" --baseline-run "$B/run" \
  --out "$base/pair-policy-calibration-UNIQUE.json"

CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$tool" holdout \
  --calibration "$base/pair-policy-calibration-UNIQUE.json" --holdout "$C/parity" --holdout-run "$C/run" \
  --out "$base/pair-policy-holdout-UNIQUE.json"

CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$tool" candidate \
  --calibration "$base/pair-policy-calibration-UNIQUE.json" --holdout "$base/pair-policy-holdout-UNIQUE.json" \
  --candidate "$D/parity" --candidate-run "$D/run" --out "$base/pair-policy-candidate-UNIQUE.json"
```

Independent run identity is inferred from distinct directories and original runner artifacts. This tool cannot prove two directory trees were not manually copied. Artifact hashes detect later changes but are not a signature against a malicious editor. For statistical claims collect substantially more independent baselines and candidate repeats and fresh data; three baselines cannot estimate rare tails. A full paired experiment still needs the separately specified document-isolation gate in `tools/paired_packs/README.md`; no performance claim follows from this screen.
