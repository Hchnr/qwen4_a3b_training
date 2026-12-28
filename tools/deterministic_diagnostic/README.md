# Opt-in PyTorch deterministic-algorithm diagnostic

`QWEN35_DETERMINISTIC_DIAG=1` is **default off**. It sets `torch.use_deterministic_algorithms(True, warn_only=False)` before CUDA initialization, after requiring `CUBLAS_WORKSPACE_CONFIG` to be set to `:4096:8` or `:16:8` before Python starts. It is restricted to full-parameter Qwen3.5 BF16 FSDP2 DP8-compatible settings, without FP8 or CPU optimizer offload. It checks the flag at every training step start and end; `run_config.json` records the flag and workspace. A changed flag or unsupported PyTorch operation stops the attempt and preserves its logs.

This setting is **global to the process**, not a causal-conv-only selector: it can choose slower algorithms or reject unrelated operations. Custom CUDA/Triton/TE/FlashQLA kernels can ignore PyTorch's policy. It is separate from Megatron `config.deterministic_mode`, which remains unchanged in this experiment. The layer60 probe showed deterministic repeated dW for this particular CUDA extension, shapes, boundaries and synthetic inputs; it does not prove deterministic training or convergence. Never enable this in the formal recipe merely because the local convolution test passed.

## Full-model diagnostic repeats

Use one otherwise idle 8-H100 node, a unique immutable `src-$rev` snapshot, the shared benchmark lock and the same 3-step `qwen35_bf16_16128_pair_parity3_baseline` source/inputs/recipe. The full parameter/optimizer/pack recorder is active; this run is **not** a performance benchmark and writes roughly 439 GiB per attempt based on previous runs. `run_repeat.sh` schedules two ON lanes in sequence, fails immediately on a failed or unsupported operation, and preserves artifacts. Before use, coordinate GPUs, verify disk and export the commit using `tools/verify_revision_snapshot.py`; create distinct attempt labels.

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
rev=REPLACE_WITH_COMMIT
export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
export QWEN35_GATE_GIT_REPO=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-deterministic-diag-1229
bash "$b/src-$rev/tools/deterministic_diagnostic/run_repeat.sh" "$rev" worker-det-repeat-UNIQUE
```

Compare the two runs with the complete full-shard comparator, raw-byte initial-weight checker, original-pack/vision/CE capture and FSDP residency verifier described in `tools/paired_packs/README.md`. First use exact equality, including every initial weight and full step-1/2/3 gradient, FP32 master, Adam moment, per-token CE and vision output. Do not equate a pass on one tensor or one step with full-model determinism. Run provenance checks require the same diagnostic flag and workspace. Preserve all failures, including an unsupported-operation error; no infinite retry or automatic threshold change.

## Independent performance cost A/B

Only after repeat results are understood, use the separate no-snapshot `run_performance.sh` runner for same-node OFF and ON attempts. Both use the exact same 24-step `qwen35_bf16_16128_g32_flashqla_core19_compact_lrope_visionstack_headag_validate24` BF16 recipe, the same `CUBLAS_WORKSPACE_CONFIG=:4096:8`, initial weights, code and GPU Adam; the only intended difference is the global flag. Alternate order or repeat pairs if needed. The runner creates unique local artifacts, never deletes the shared lock, checks all GPUs are idle, requires rank exits, validates source snapshot before/after, audits original pack trace, records per-rank retry counts and derives effective MFU from real sample traces. It does not use parity hooks or saved diagnostic tensor snapshots.

```bash
bash "$b/src-$rev/tools/deterministic_diagnostic/run_performance.sh" "$rev" worker-det-off-UNIQUE off
bash "$b/src-$rev/tools/deterministic_diagnostic/run_performance.sh" "$rev" worker-det-on-UNIQUE on
```

Require identical original pack/label/pixel fingerprints and report 20 timed steps (5–24), nonpadding throughput, effective MFU, peak allocated/reserved and per-rank allocator retries, finite loss/grad norm and zero skipped updates. `CUBLAS_WORKSPACE_CONFIG` itself may affect both timings; this comparison isolates the flag only relative to that explicitly fixed workspace, not to a previous run without it. If ON fails at a custom kernel, report the actual exception; do not disable enforcement or count an incomplete run as MFU. Both full-model support and throughput cost remain unmeasured until these trials run.
