# 4K CPU optimizer thread-count experiment

This is a default-off, local/no-save diagnostic, not a measured speedup.
The existing 4K CE64 launcher exports `OMP_NUM_THREADS=2`; the actual PyTorch
intra-op count during its optimizer updates was not recorded. Its rank-local
optimizer bucket intervals include preflight, D2H, CPU AdamW, H2D and sync.

Use identical copies of this source for a fresh baseline and candidate, with
`QWEN_FLASH_DIAGNOSTIC_OMP_THREADS=2` and `=8` respectively. The launcher
sets `OMP_NUM_THREADS` to match. The run snapshot binds the requested and
observed intra-op count across WORLD; the bucketed optimizer checks it again
inside its existing synchronized preflight on every update. Both values are
restricted to the 60-step, local 4K, TP1 chunked-CE diagnostic. This changes
the whole process's intra-op setting, not just CPU AdamW.

Before any launch:

* Adapt the exact-SHA source/data admission gate to the precise new files;
  retain every original audit and reject unlisted, missing or altered files.
* Verify actual `torch.get_num_threads()` at initialization and each update,
  GPU/NUMA CPU affinity, available host memory, and data identity on both
  nodes. The existing memory headroom is small and extra threads may add load.
* Run a two-rank Megatron FSDP v2 + CPU AdamW numerical/update contract and
  WORLD mismatch/failure injection. The small local CPU test does not prove
  distributed training or full-model behavior.
* Compare identical 50-step coordinator windows and real token/model FLOPs,
  report optimizer event timing, host/GPU load and abnormal exits. Keep the
  repeated fixed-data limitation and do not infer causality from one run.

The local CPU test checks environment validation, PyTorch intra-op count in
fresh processes, refusal of unsynchronized optimizer preflight and bitwise
equality of three small fused AdamW updates at 2 versus 8 threads. It does not
measure end-to-end speed, GPU communication, 180B convergence or MFU.
