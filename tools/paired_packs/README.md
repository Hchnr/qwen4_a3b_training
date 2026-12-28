# Pairing fixed Action58 packs (experimental, default off)

The `pair_fixed_packs` option is an unvalidated experiment. It does not truncate or repack documents: the original fixed DP8 loader builds and balances four 16,128-token logical packs per optimizer update per rank. The adapter consumes adjacent pairs and concatenates them as a single `[1, 32256]` THD model input; this is **not** native `[2, 16128]` batching. Separate packed boundaries, precomputed position IDs, pixel/grid order and independently shifted labels are preserved. Original pack ownership and reporting remain four slots; the model executes twice, with GBS32 and Megatron MBS2/GA2. Cross-entropy is still computed for all rows and the whole vocabulary. FP32 accumulation order, BF16 GEMM shape, image-balance decisions and thus bit patterns may change. Independent GPU validation is mandatory before performance use.

The candidate configuration `qwen35_bf16_16128_pair_fixed_pack_ffn4_probe8.toml` retains four FFN projections and fully replays GDN to reduce the higher activation peak. Other baseline features (full vocab token-chunked head, vision sharding/residency and static compilation) remain selected. This is a memory-first screening configuration and may have worse MFU than baseline; there is no measured gain. It requires no CPU offload or FP8. Eight-step measurements, if the gates pass, must be followed by same-node paired baseline and 24-step validation.

## Required gates before any training benchmark

1. Confirm the original four execution slots, per-pack token/label/mask/pixel/grid/position content and THD offset sequences exactly match between baseline and candidate for every rank and update, including the unmodified pack-boundary offsets and padded logical spans. Verify all 32 packs occur once per update, same loss masks and exact integer supervised-token counts; verify optimizer-step global counts are identical. The adapter must be compared to the same input assignments, not fresh 32K repacking.
2. On the target GPU stack, run **two independent baseline repeats first** with the same seed and all train settings as the candidate except `MBS1/GA4` and this adapter. Establish whether repeated full forward rows, every parameter gradient, all FP32 master weights and Adam moments are exactly reproducible, including rank/pack-specific vision outputs. If not reproducible, stop and analyze the measured baseline variation; do not invent or relax a tolerance.
3. Run the paired candidate from the identical initial weights with identical per-rank four balanced pack slots. Compare every row of per-token full-vocabulary CE, all available language hidden outputs and visual embeddings, all parameter gradients after full DP reduction and global token normalization, and FP32 master weights and both optimizer moments for several complete GPU AdamW updates. Compare per-tensor maximum absolute/relative error and relative L2 to the established baseline distribution. Bitwise discrepancies do not themselves establish a bug because GEMM row/chunk shape and reduction grouping differ; they require an explicitly justified acceptance rule from actual baseline and numeric analysis. Require finite outputs, no missing/extra parameter, no skipped update, and exact integer token and mask counts. Full-vocab CE must not be replaced by supervised-only projections.
4. Capture peak allocated/reserved memory and per-rank allocator retries, plus all rerun/dataloader/trace/integrity diagnostics. Stop on OOM, nonfinite values, mismatched batches, missing gradients, or failed/inconclusive numeric gates; do not report an MFU.

The isolated CPU tests cover concatenation, both physical and logical boundaries, labels/masks, pixel and grid ordering, per-pack loss/count reporting, guards, and cache invalidation. They do not validate the GPU kernels, multi-rank distributed reductions, full model, convergence or performance.

## Full-model diagnostic runner and required audit sequence

The recorder is gated by `QWEN35_PARITY_DIR` and fresh 3-step no-checkpoint runs. It writes full parameter and optimizer shards, and for every execution slot writes original token/label/mask/position tensors, THD segment lengths, vision grids, every full-vocabulary per-token CE value and all native vision/deepstack outputs. Inputs and outputs are recorded before the optimizer step. The FSDP hook additionally records the actual `reduce_grads` and `reshard_after_backward` flags of the resident vision unit at every physical call; these are state observations, not an NCCL collective trace. The gate compares all reduced parameter gradients and multi-step weight/Adam shards, which is also needed to detect an ineffective final sync. The gate requires at least two distinct supervised-token counts per update.

On one idle 8×H100 node, after deploying an immutable source snapshot named `$b/src-$rev` and checking that the container stack and local initial weights match the pinned versions, run sequentially with distinct labels. Three recorded training lanes occupy roughly 1.3 TiB according to the preceding 9.4B diagnostic (439 GiB per 3-step lane), plus at least another 439 GiB for the perturbed lane; leave substantial free disk for raw logs and comparisons. Prior similar runs started roughly 7–10 minutes apart; reserve 30–50 minutes for four lanes plus compilation/retries and potentially substantial independent CPU comparison time. Timings are planning estimates, not measurements of this gate. All node GPU compute processes must be absent; the runner uses the common lock without unlinking it.

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
rev=REPLACE_WITH_COMMITTED_SOURCE_REVISION
repo="$b/src-$rev"
export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
env -u QWEN35_PAIR_ISOLATION bash "$repo/tools/run_full_model_parity.sh" pair-base-a-UNIQUE "$rev" qwen35_bf16_16128_pair_parity3_baseline
env -u QWEN35_PAIR_ISOLATION bash "$repo/tools/run_full_model_parity.sh" pair-base-b-UNIQUE "$rev" qwen35_bf16_16128_pair_parity3_baseline
```

The isolation lane intentionally alters one ordinary input token in the first document of each pair. Its trace is explicitly marked perturbed, it has no integrity PASS, and the standard training/performance audit rejects it. It is never used for MFU. Run the isolation comparison only after the regular paired candidate passes its data and numerical gates; initial weights must match bit-for-bit. Only the first update is used for isolation, since its altered gradient changes later model weights. Compare all remaining token CE rows in the first pack and all rows in the second pack, plus all visual outputs. A cross-document change is a failure against the tolerance independently established by repeated unchanged runs.

Set `A`, `B`, `C` and `I` to the four *node-local attempt directories* under `/tmp/qwen35-bf16-PXjBhe/`. First compare A/B exactly, including input hashes, vision outputs and per-row CE. If any baseline values differ, stop and analyze that variation before choosing a justified threshold; do not use candidate results to choose it. The complete comparator requires explicit tolerances and checks every tensor and shard, exact global shape and coverage, FSDP layout, trace routing, optimizer metadata and initial weights. Also use the raw-byte initial-weights checker; the expected 640 tensors/9,409,813,744 elements are specific to this revision and must be revalidated when the model changes.

```bash
p="$BF16_PY"
"$p" "$repo/tools/compare_full_model_parity.py" "$A/parity" "$B/parity" --reference-run "$A/run" --candidate-run "$B/run" --steps 3 --comparison repeat --atol 0 --rtol 0 --loss-atol 0 --loss-rtol 0 --out "$A/repeat-full.json"
"$p" "$repo/tools/compare_pair_pack_capture.py" "$A/parity" "$B/parity" --steps 3 --atol 0 --rtol 0 --out "$A/repeat-packs.json"
"$p" "$repo/tools/compare_initial_weights_bitwise.py" "$A/parity" "$B/parity" --reference-run "$A/run" --candidate-run "$B/run" --steps 3 --comparison repeat --expected-tensors 640 --expected-elements 9409813744 --out "$A/repeat-initial.json"
```

Only after the baseline is understood, run the paired and isolation lanes:

```bash
env -u QWEN35_PAIR_ISOLATION bash "$repo/tools/run_full_model_parity.sh" pair-candidate-UNIQUE "$rev" qwen35_bf16_16128_pair_parity3_paired
QWEN35_PAIR_ISOLATION=1 bash "$repo/tools/run_full_model_parity.sh" pair-isolation-UNIQUE "$rev" qwen35_bf16_16128_pair_parity3_paired
```

Use independently justified tolerance variables `AUDIT_ATOL`, `AUDIT_RTOL`, `LOSS_ATOL`, `LOSS_RTOL`, `ROW_ATOL` and `ROW_RTOL` for all following comparisons. These commands write complete auditable results and fail on violations; they do not establish convergence by themselves.

```bash
"$p" "$repo/tools/compare_full_model_parity.py" "$A/parity" "$C/parity" --reference-run "$A/run" --candidate-run "$C/run" --steps 3 --comparison paired --atol "$AUDIT_ATOL" --rtol "$AUDIT_RTOL" --loss-atol "$LOSS_ATOL" --loss-rtol "$LOSS_RTOL" --out "$C/full.json"
"$p" "$repo/tools/compare_pair_pack_capture.py" "$A/parity" "$C/parity" --steps 3 --atol "$ROW_ATOL" --rtol "$ROW_RTOL" --out "$C/packs.json"
"$p" "$repo/tools/compare_initial_weights_bitwise.py" "$A/parity" "$C/parity" --reference-run "$A/run" --candidate-run "$C/run" --steps 3 --comparison paired --expected-tensors 640 --expected-elements 9409813744 --out "$C/initial.json"
"$p" "$repo/tools/verify_pair_residency.py" "$A/parity" "$C/parity" --steps 3 --out "$C/residency.json"
"$p" "$repo/tools/compare_pair_isolation.py" "$C/parity" "$I/parity" --atol "$ROW_ATOL" --rtol "$ROW_RTOL" --out "$I/isolation.json"
```

All results and run exits must pass before the 8-step performance screen. The full gate remains unrun: CPU tests of the observer and comparator do not prove that the pinned native GPU hook, allocator budget, grouped reductions, captured vision routing, or container stack work at 32,256 physical THD rows. A failed/OOM diagnostic must be retained and diagnosed before any further attempt.

For a pair gate, set `QWEN35_GATE_GIT_REPO` to the isolated Git worktree containing `rev`. Export a fresh snapshot before scheduling; never reuse or overwrite an existing directory. Both the sequential baseline launcher and each individual lane verify every tracked file's content, executable mode, symlink target and complete file inventory against the committed Git archive. Each lane re-verifies after training; Python bytecode writes are disabled. Example:

```bash
export QWEN35_GATE_GIT_REPO=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-pairpack-1229
rev=REPLACE_WITH_COMMITTED_SOURCE_REVISION
repo="$b/src-$rev"
test ! -e "$repo" && mkdir "$repo"
git -C "$QWEN35_GATE_GIT_REPO" archive --format=tar "$rev" | tar -xf - -C "$repo"
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$rev"
chmod -R a-w "$repo"
# On the chosen idle worker only, after coordinating other GPU users:
bash "$repo/tools/run_pair_baselines.sh" "$rev" worker-pair-baseline-UNIQUE
```

The sequential launcher reserves no GPU while waiting: each baseline acquires the existing node lock independently and refuses to run if another CUDA compute process exists. A failed lock, run, integrity audit, snapshot verification or existing attempt label stops the sequence before the next lane. It does not run the candidate or isolation lane. Retain both attempts and analyze baseline reproducibility before deciding whether a candidate is meaningful.
