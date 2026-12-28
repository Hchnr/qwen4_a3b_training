# SM margin parity gate

Single-node diagnostic; it is **not** an end-to-end multimodal training test or a performance benchmark. Run only after obtaining the same node's benchmark lock and checking all GPU compute applications are absent. The runner does both and never removes the lock. It uses two H100s and does not run with FP8. The runner fails on occupied GPUs, under 250 GB available disk, missing target observation or any unequal/nonfinite tensor. Artifacts may take roughly 180–220 GB; allow up to one hour per lane plus comparison, depending on local disk.

Each lane is a fresh torchrun process: two independent unset-environment baselines then `NVTE_EXT_MARGIN_SM=8`. The baselines must be bitwise identical across every element before the comparison against margin is considered meaningful. A baseline discrepancy is `BASELINE_NONDETERMINISTIC` (inconclusive), not a widened tolerance. A candidate difference is `MARGIN_MISMATCH`, not automatically a defect. Full forward outputs, input gradients, local-shard weight gradients, initial and updated weights, GPU FP32 masters and AdamW moments are stored for three updates with GA4. Training tensors and optimizer remain on GPU; diagnostic copies are written to local disk. Three real 16128-row projection shapes are tested: 4096→12352, 4096→24576 and 12288→4096. Each rank receives identical deterministic lane-specific input and initial state across all three lanes. This does not prove multimodal or full-model convergence.

The diagnostic LD_PRELOAD interposer logs successful cuBLASLt SM-count descriptor assignments and forwards all arguments unchanged. `margin8` must observe rank-specific `sm_count-8`; H100 with 132 SMs should show 124. The baseline is **unset**, never `NVTE_EXT_MARGIN_SM=0` (the latter changes the cuBLASLt descriptor to the full SM count in TE 2.22). The hook only observes descriptor setting, not the CUDA hardware scheduling outcome.

After preparing a clean deployment of this commit and the pinned TE runtime on the chosen node, the unique command is:

```bash
BF16_PY=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python \
  bash tools/sm_margin_gate/run_gate.sh /tmp/qwen35-bf16-PXjBhe/sm-margin-gate-UNIQUE-ID
```

`driver.log`, lane logs with child rank output, `driver.exit`, `compare.json`, per-rank manifests and complete tensor artifacts are preserved. A missing `compare.json`, nonzero `driver.exit`, timeout or nonzero child exit means no valid gate result. The process group / command line are shown in the lane logs by torchrun; run under your normal monitored driver if lifecycle information is needed.
