# Preregistered three-step screening (diagnostics only)

This is a conservative engineering screen, **not a theorem or a convergence test**. It is scoped to the existing 24,576-token, GA3, DP8, three-step BF16 full-model capture, including real Action58 images. It requires complete initial weights, gradients, BF16 model weights, both FP32 Adam moments and every FP32 master shard. Signed int16 master remainders are reconstructed with their corresponding BF16 model weights. The input audit, run settings, all 72 packed image/text/label/mask traces, routing and rank shards must agree; independent diagnostic files must have `exit=0` and `integrity.json` PASS. It does not certify other shapes, datasets, longer training, or production use.

The **exact immutable policy is in `POLICY`**. Calibration uses A and B only. Each global tensor and step gets limits derived from their differences, capped by independently fixed 1% relative RMS and 10% relative maximum with fixed absolute floors. The latter means 10% of the *whole tensor's RMS*, plus eight absolute floors; it is not 10% per element. A BF16 floor is 2^-8 times the tensor RMS, not an elementwise ULP. FP32 uses 2^-16 and both have 1e-12 absolute floor. Weights and masters in step 2/3 additionally must differ by no more than 1% of the reference update RMS, with the same floor. Initial weights, step-1 BF16 weights and step-1 reconstructed masters must agree exactly between runs. Step 1 must have zero LR and the reference BF16 weights must equal captured initial weights.

**Master limitation:** the capture does not include pre-step-1 FP32 master bits. The screen uses the reconstructed post-step-1 master as the initial master for later update comparisons, conditional on zero LR and exact pairwise step-1 masters. It cannot independently prove that no change happened to the uncaptured pre-step-1 master.

A/B must first satisfy all hard caps, or calibration is `INCONCLUSIVE`. Frozen thresholds are written with hashes of input manifests, traces, run configuration, the policy and its comparator. Holdout C is never passed into calibration. If calibration is valid, C is independently compared to A and to B against the frozen thresholds; any failure is `INCONCLUSIVE`. Only a `VALIDATED` holdout permits comparison of the candidate against A; any threshold failure is `MISMATCH`. `SCREEN_PASS` means only this screen passed. No command computes or changes limits from C or candidate data. Fresh files are always created exclusively; errors produce an `INCONCLUSIVE` artifact without replacing any existing file.

Each comparison streams all files, verifies payload checksums, compares every global shard and reconstructs masters; it is CPU and I/O intensive. Actual A/B snapshots occupy **438.18 GiB each**. A rough logical-read estimate is ~2 TiB per pair (verification, comparing both sides, master reconstruction and update reference), not including page-cache effects. Calibration runs one pair; holdout two; candidate one: ~8 TiB in total. Duration depends heavily on node disk, memory cache, CPU and competing workloads; the existing original A/B comparison took about an hour while the node was active. Never overlap with throughput measurement. Artifacts are comparatively small JSON files; the input capture remains unchanged. Be prepared for early `INCONCLUSIVE` due to naturally varying baselines, in which case do not run later stages or relax the policy.

Example on the node that owns the raw `/tmp` snapshots. Set paths explicitly; use new artifact names each time. Run the commands sequentially, inspect each output `status`, and proceed only when it is respectively `CALIBRATED`, then `VALIDATED`. Commands never overwrite existing outputs.

```bash
repo=/path/to/isolated/worktree
py=/path/to/venv/bin/python
base=/tmp/qwen35-bf16-PXjBhe
A="$base/master-24576-mixed-parity-base-a-1229a"
B="$base/master-24576-mixed-parity-base-b-1229a"
C="$base/master-24576-mixed-parity-base-c-1229a"
D="$base/master-24576-mixed-parity-core6-1229a"
tool="$repo/tools/full_model_parity_policy/policy.py"

CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$tool" calibrate \
  --reference "$A/parity" --reference-run "$A/run" --baseline "$B/parity" --baseline-run "$B/run" \
  --out "$base/policy-calibration-unique.json"

CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$tool" holdout \
  --calibration "$base/policy-calibration-unique.json" --holdout "$C/parity" --holdout-run "$C/run" \
  --out "$base/policy-holdout-unique.json"

CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$tool" candidate \
  --calibration "$base/policy-calibration-unique.json" --holdout "$base/policy-holdout-unique.json" \
  --candidate "$D/parity" --candidate-run "$D/run" --out "$base/policy-candidate-unique.json"
```

Independent run identity is inferred from distinct directories and original runner artifacts. This tool cannot prove that two directory trees were not manually copied. The summary artifact hashes detect later changes but are not a cryptographic signature against a malicious editor. For stronger statistical claims collect substantially more independent baselines and candidate repeats, define a new policy before examining new candidates, and evaluate fresh data; three baselines do not estimate rare tails.
