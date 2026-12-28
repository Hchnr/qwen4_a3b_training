# Layer-60 causal convolution reproducibility probe

This is an opt-in diagnostic, not a training experiment or a performance benchmark. A/B full-model snapshots had identical first-step CE and vision outputs, identical initial parameters, and identical output-head/final-norm/decoder 63–61 gradients. The earliest backward parameter shard difference observed was layer 60's GDN `conv1d.weight` (two post-FSDP-reduction shards differed by one element each). A weight-gradient difference does not prove the convolution's dX caused later deviations; a rank's FSDP shard contains reduced contributions from **all eight execution ranks**.

The production source calls the SM90 causal-conv1d 1.7.0 CUDA extension at `cd81f0413cad2fc1e6f17e785ac39f59aae690cd` through `_packed_conv`. It uses a BF16 projected QKV view `[1,16128,8192]` with outer stride from `[1,16128,12352]`, BF16 depthwise weight `[8192,4]`, SiLU, no bias and physical document boundaries. An older core24 rank6 Nsight capture contains `causal_conv1d_channellast_bwd_kernel<Causal_conv1d_channellast_bwd_kernel_traits<128,4,128,true,true,BF16,BF16>,true,false,false>`. Its identity applies to that trace; this probe does not assert that the exact same kernel is selected without profiling.

The script reconstructs the real layer-60 initial BF16 weight using all eight verified FSDP shards. It reads the original step-1 training trace and validates the complete set of 32 `(execution_rank, execution_slot)` routes, exact physical segment boundaries, data/pixel fingerprints, owner rank, and shard offsets. It runs each route separately with the original 12,352-wide input stride. **x and dY are seeded synthetic data**: the full-model snapshots did not record the internal convolution activations or upstream gradients. Therefore a reproduced difference identifies possible native-kernel nondeterminism under these inputs; a clean result cannot rule out the real training divergence.

For each route the diagnostic runs the same production native CUDA operator twice with identical weight/x/dY, compares *all* y, dX and dW elements exactly, and reports each of the eight dW channel ranges separately without confusing them with actual distributed reduced shards. It repeats the native calls with PyTorch's deterministic flag enabled and reports if the extension rejects that mode. The flag is an API setting and is **not proof** the custom extension selects a deterministic algorithm. A separate analytic reference accumulates the four causal lags in fixed FP32 order, applies SiLU and its analytic derivative, computes dX/dW using per-channel fixed torch reductions, enables deterministic algorithms, and repeats itself. Report native vs reference error and all repeat differences; do not choose a tolerance after looking at candidate data. The reference may differ numerically because it uses a different reduction order and is not a drop-in production replacement. No full-model result or MFU is inferred.

CPU tests verify the analytic reference against independently constructed FP64 autograd, document isolation, every execution-route assignment, and SHA-checked real-weight reconstruction. They do not run the GPU kernel. The probe needs one H100 but takes the existing **whole-node** GPU lock and requires all GPUs idle. It can be storage/CPU intensive; the 32 cases each include two default-native calls, two flag-enabled native calls (unless rejected), and two deterministic reference calls. Reserve up to the 30-minute timeout, more only after investigating a timeout. Raw run log and per-route summary are retained locally. Never run concurrently with the current full-model worker diagnostic.

After coordinating the node, export the committed revision to a fresh immutable `src-$rev` snapshot and check it with `tools/verify_revision_snapshot.py` (as in `tools/paired_packs/README.md`). Example command on the worker, with a unique label:

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
rev=REPLACE_WITH_COMMIT
export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
export QWEN35_GATE_GIT_REPO=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-conv-repeat-1229
bash "$b/src-$rev/tools/conv_repeat/run_gate.sh" "$rev" worker-conv-repeat-UNIQUE \
  /tmp/qwen35-bf16-PXjBhe/worker-pair-baseline-3b15103-1229a-a
```

The worker's `/tmp/qwen35-bf16-PXjBhe/<label>/driver.log`, `result.json` and `exit` are authoritative. Incomplete output, nonzero exit, a failed snapshot check, missing CUDA device, or busy node is not a valid comparison. A second test with actual captured x/dY from the identical full model, plus the real FSDP reduce order, is still necessary before attributing a baseline deviation to this kernel.
