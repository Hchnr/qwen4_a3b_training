# Conditional GA4 vs paired GA2 performance screen

**Numerical equivalence remains inconclusive.** These are performance screens only. Do not interpret a successful 24-step run or a matched input audit as correctness acceptance or permission to promote the paired path.

The two configs use the same 24-step optimizer horizon, original Action58 fixed data, DP8, GBS32, 16,128-token pack boundaries, BF16, full vocabulary, GPU AdamW, static compiled units, full GDN recomputation and four retained FFN projections. They differ only in execution: baseline MBS1/GA4 and the experimental paired path, which concatenates two original packs into `[1,32256]` and uses nominal MBS2/physical GA2. This is not the existing fastest FFN32/core19 recipe; it is a memory-first comparison of the batch scheduling itself.

The recorder uses no parity snapshots. Model/data inputs and counting are checked from all original 32 pack traces per update. `compare_performance.py` checks GA2 × two packs = 4 logical packs/rank and computes the same effective FLOP formula as the control from each pack's actual nonpadding tokens and image grids, excluding replay and padding. It uses 989.4 TFLOP/s BF16 peak per H100 and times steps 5–24. `audit_training_run.py` separately reconstructs supervised CE/counts and validates each pack, while `audit_fixed_longer.py` independently rereads traces, telemetry and effective MFU using this exact checkout's current analyzer. Its telemetry loader hook observes the **four original pack reads**, while physical model forward/backward runs twice; these quantities must not be confused.

A completed 3-step paired diagnostic's actual trace was exercised offline: 96 original packs across 8 ranks, physical GA2/logical slots4, exactly 32×16128 physical positions per update, and source/image/label/boundary hashes match the GA4 baseline. No timing or MFU from that diagnostic is used here.

## Run only after coordination

Deploy a clean Git archive into a fresh, read-only `$b/src-$revision`, and verify it against this committed worktree with `tools/verify_revision_snapshot.py`. The controller below runs the control first, then starts the paired screen **only if the control training, source recheck, performance calculation and both original-pack audits succeed**. Each run requires the shared benchmark lock and refuses all existing GPU compute processes. It preserves failed logs, uses no CPU offload, and runs no parity snapshots. On a failure, the sequence stops and does not retry. Both modes use the same node and software environment.

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
revision=REPLACE_WITH_COMMITTED_REVISION
export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
export QWEN35_GATE_GIT_REPO=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-paired-perf-1229
PYTHONDONTWRITEBYTECODE=1 bash "$b/src-$revision/tools/run_pair_perf24_sequence.sh" "$revision" UNIQUE_PREFIX
```

Local artifacts are `/tmp/qwen35-bf16-PXjBhe/UNIQUE_PREFIX-{control,paired}`. Shared summaries are `$b/results/<label>` and `$b/<label>-longer-audit/replay-audit.json`, with `<label>.driver` retaining supervisor output. `exit` is the training exit; `supervisor.exit` also covers auditing. All must be 0/PASS. Unexpected rank counts, input mismatch, OOM/retries, nonfinite loss, skipped updates, source changes or audit failure must be reported, not inferred as successful performance. Compare the two completed screens using the current `compare_performance.py` and the same sample identities; the script identifies paired batch settings as performance differences while requiring original-pack identity.

The separate `tools/run_pair_ffn_probe8.sh REV LABEL 4|12|16|20` runs a conditional
8-step paired screening with four warmup and four timed updates. All four
configs are identical except the number of retained FFN projections. Run the
4-layer control first, then 12 and 16 sequentially only after reviewing the
previous result and memory. Screen 20 only when 16 peaks below 70 GiB, has
zero allocator retries on every rank, and is otherwise healthy; do not combine these 4 timed steps with the 24-step
results or describe this as an accuracy gate. Each invocation checks the same
lock, source snapshot, full trace, effective FLOP reconstruction and integrity
as the 24-step runner. The paired equivalence gate remains inconclusive.
