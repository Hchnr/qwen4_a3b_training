# 24K full-model mixed-replay diagnostic

This is a bounded correctness diagnostic, not a benchmark and not a production recipe. The default 32-FFN guard is unchanged. The explicit mixed-replay option is limited to fixed Action58 24,576/GBS24/DP8/GA3 BF16 and at most three updates. The native TE/FlashQLA two-rank gate is a prerequisite, not proof of the full model.

The parity probe is enabled only by a unique absolute QWEN35_PARITY_DIR; the runner sets it to its own node-local directory. It streams every trainable parameter's complete FP32 decoupled gradient after optimizer preparation and before clipping, BF16/FP32 model weights before training and after each update, and all TE Adam moment and FP32 master/remainder shards after each update. Each tensor includes a content hash, parameter name, global shape, shard offset and mesh; binary and manifest files are created exclusively. Temporary CPU copies are used only to inspect/write data. Training weights, gradients, optimizer state and optimizer computations remain on the GPU.

Snapshots are large: roughly 0.5 TB per three-step attempt for a 9.4B model, depending on state and dtype. They stay on the owning node's /tmp. Check local disk and preserve the directories. Collection synchronizes and performs extensive I/O; recorded training timings cannot be used as MFU.

## Minimal sequence

Use one idle eight-H100 node and the same committed source snapshot for all runs. The runner acquires the existing benchmark lock without unlinking it, checks CUDA compute processes, requires fresh initialization, creates unique labels and records the node-local exit status. First archive the committed revision to the shared source snapshot directory.

    b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
    revision=REPLACE_WITH_COMMIT
    repo="$b/src-$revision"
    export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
    bash "$repo/tools/run_full_model_parity.sh" q35-parity-base-a "$revision" qwen35_bf16_24576_g24_flashqla_lrope_visionstack_ffn12_parity3_baseline
    bash "$repo/tools/run_full_model_parity.sh" q35-parity-base-b "$revision" qwen35_bf16_24576_g24_flashqla_lrope_visionstack_ffn12_parity3_baseline
    bash "$repo/tools/run_full_model_parity.sh" q35-parity-core6 "$revision" qwen35_bf16_24576_g24_flashqla_lrope_visionstack_ffn12_parity3_core6

Labels are examples: use unique names and inspect each node-local exit file before proceeding. No rank may have a missing complete.json. The runner refuses an existing label or rank snapshot.

First compare the two baseline repeats with exact tolerances to establish reproducibility; if they differ, inspect per-tensor errors and the source of nondeterminism before setting a justified tolerance. Do not choose a tolerance after seeing the candidate merely to make it pass. The comparator requires explicit gradient/state and loss tolerances, verifies every checksum and full global tensor coverage, matches parameters by name and global shard offsets even if rank ownership or entry order differs, reconstructs FP32 master values from BF16 weights and signed 16-bit remainders, and rejects missing states, differing initial weights, unrelated configuration changes, changed input/image hashes, or a missing execution route.

    base=/tmp/qwen35-bf16-PXjBhe
    python3 "$repo/tools/compare_full_model_parity.py" \
      "$base/q35-parity-base-a/parity" "$base/q35-parity-base-b/parity" \
      --reference-run "$base/q35-parity-base-a/run" --candidate-run "$base/q35-parity-base-b/run" \
      --steps 3 --comparison repeat --atol 0 --rtol 0 --loss-atol 0 --loss-rtol 0 \
      --out "$base/q35-parity-base-repeat.json"

Only after the repeat is understood, run the mixed comparison with explicitly chosen tolerances and a new output path. This example uses exact parity; any nonzero tolerance must be independently justified from the repeat and reported.

    python3 "$repo/tools/compare_full_model_parity.py" \
      "$base/q35-parity-base-a/parity" "$base/q35-parity-core6/parity" \
      --reference-run "$base/q35-parity-base-a/run" --candidate-run "$base/q35-parity-core6/run" \
      --steps 3 --comparison mixed --atol 0 --rtol 0 --loss-atol 0 --loss-rtol 0 \
      --out "$base/q35-parity-mixed.json"

A passing finite three-step check covers only these fixed real multimodal samples and this distributed configuration. It does not establish long-term convergence, correctness for other pack lengths or unseen data, or permission to remove the default guard. Longer performance tests require a separately reviewed extension after this evidence is evaluated.
