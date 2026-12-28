# Causal-conv-only deterministic diagnostic

Two sequential 3-step full-model GA4 baseline captures with fixed 16128 packs, the existing real data, GPU Adam, and the same complete snapshots as the previous baseline. These are diagnostics, not a performance benchmark or proof of end-to-end determinism. Expect about 439 GiB node-local output per lane. Coordinate an idle eight-GPU node and capacity first.

The runner exports `CAUSAL_CONV1D_DETERMINISTIC=1` before any rank is started, verifies the exact built extension SHA-256 and Git snapshot, and leaves PyTorch global deterministic off. Startup and each step boundary check the environment and global state; each rank logs both. Unlike the earlier global strict experiment, it does not set `CUBLAS_WORKSPACE_CONFIG` or change PyTorch global flags. A 3-step failure stops before the second lane. It uses the existing node-local lock, checks all compute apps are absent inside the lock, and retains all outputs. The environment setting applies to every causal-conv backward in the process, not other operations. No code changes it during execution.

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
rev=FULL_COMMIT_HASH
export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
export QWEN35_GATE_GIT_REPO=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-conv-deterministic-diag-1229
bash "$b/src-$rev/tools/conv_deterministic_diagnostic/run_repeat.sh" "$rev" UNIQUE_LABEL
```

Verify the complete rank captures, exact input and initialization equality and describe all-shard gradient/optimizer/CE/vision differences against previous baselines. Source analysis suggests this extension flag uses a fixed-order dweight reduction, but the exact flag path and its effect on the real model have not yet been tested. Do not relax frozen parity rules based on observed candidate values or label these diagnostic runs a correctness or convergence pass.
