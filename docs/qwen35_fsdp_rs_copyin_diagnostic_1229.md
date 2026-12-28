# Qwen3.5-9B FSDP reduce-scatter copy-in profile, 2026-12-29

The opt-in diagnostic measured **11.61–11.70 ms per step** of GPU kernel time in the screened single-tensor layout pool. The agreed threshold for starting a reduction change is 50 ms/step, so **do not implement a single-tensor reduction fast path on this evidence**. The number is a kernel-time upper bound, not a measured end-to-end improvement or a proof that zero-copy reduction is safe.

## Capture and audit

- Eight H100 GPUs; original BF16 Qwen3.5-9B recipe `qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_profile8`, GBS 32, GA 4, PP 1, FSDP2; no FP8 or CPU optimizer offload. Training code is snapshot `d16014b` (base `cf9a104` plus default-off diagnostic); launcher is `044ebd1`. The recovered shared runtime venv supplies Transformer Engine. Nsight samples only ranks 0 and 6. Eight steps completed; node-local exit status was 0.
- Rank 0 and rank 6 each have 273 copy-in ranges in step 5 and 273 in step 6. Their markers link by same host thread and CUDA runtime correlation ID to exactly 546 `chunk_cat_cuda_kernel` launches per rank; zero unmatched markers and zero ambiguous matches. Timings in the table are the total kernel duration divided by two steps, with no claim of critical-path exposure.
- The marker is inserted immediately around the original `foreach_reduce_scatter_copy_in`, recording tensor and output metadata. A single-tensor *layout candidate* requires one contiguous gradient, matching input/output dtype and numel, and dim0 divisible by the FSDP world size. This omits stream, storage ownership and lifetime, predivide/mutation, autograd and distributed correctness checks.
- Per-rank forward sequence modulo GA is an **inferred** microbatch index for the PP1 immediate-backward schedule, not an independent autograd identity. Diagnostic instrumentation, Nsight and concurrent worker-node visual diagnostics perturb performance; no MFU is inferred. Shared NFS was accessed concurrently. Never compare the captured step time as a performance benchmark.

| FSDP copy-in group | Calls/step | Rank 0 kernel ms/step | Rank 6 kernel ms/step |
|---|---:|---:|---:|
| Single tensor passing layout screen | 8 | 11.699 | 11.614 |
| 3 tensors | 128 | 28.967 | 28.467 |
| 7 tensors | 96 | 9.596 | 9.508 |
| 5 tensors | 32 | 2.761 | 2.718 |
| 324 tensors | 1 | 0.698 | 0.703 |
| 6 tensors | 4 | 0.231 | 0.230 |
| 4 tensors | 4 | 0.029 | 0.027 |

The single-tensor candidates have BF16 shape `[248320, 4096]`, stride `[4096, 1]`, world size 8 and no dim0 padding, distributed as two calls in each inferred microbatch per step. The marker does not identify the owning parameter; do not infer it from shape alone. The 3- and 7-tensor groups together represent about 38 ms of kernel sum per step, but FSDP packs multiple rank shards into a rank-major communication buffer; a simple view is not generally equivalent. No ≥50 ms/step implementation or correctness result has been demonstrated.

## Artifacts and reproduction

Archive: `/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/master-fsdp-copyin-rank06-diag-1229b-archive/`. It contains both original `.nsys-rep` files, SQLite exports, analyzer JSON, original training and driver logs, step metrics, run config, `exit`, and `SHA256SUMS`. The initial attempt `1229a` failed before training due to an incorrectly selected old Python environment; its driver, train log, and exit code are also retained. The successful run uses the recovered shared Python environment.

`tools/analyze_fsdp_rs_diag_profile.py` performs the marker → runtime → CUDA kernel correlation. `tools/run_fsdp_rs_diag_profile.py` validates the full source snapshot and pins the FlashQLA-specific driver, causal-conv and shared TE environment; `tests/unit/test_fsdp_copy_diagnostic.py`, `tests/unit/test_fsdp_rs_profile_preflight.py` and `tests/unit/test_analyze_fsdp_rs_diag_profile.py` cover CPU-side behavior. Running the profile requires an independently coordinated node lock and empty GPUs; the analyzer itself is CPU-only. Output file collisions are rejected. The two-rank capture is an eight-GPU training run with two ranks profiled.
