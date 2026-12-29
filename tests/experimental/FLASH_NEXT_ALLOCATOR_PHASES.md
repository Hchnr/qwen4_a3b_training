# First-step allocator phase diagnostic

`tools/flash_next_allocator_phases.py` is a separate, opt-in entry point; normal
training never imports it. It records only step zero and only CPU scalar data.
Normal training, CUDA allocator state, stats reset and collectives are not
intentionally modified. Calls into `memory_stats` take allocator locks and every
record is flushed to a fresh rank-local file: this changes host timing and can
change CUDA work scheduling, tensor lifetimes and memory peaks. Compare a
separate uninstrumented run; do not call the observed peak an undisturbed peak.

It samples on entry to forward/backward, QSA core/KL, FSDP unshard, inner/outer
gradient reductions and finish-grad-sync, Megatron's `finalize_model_grads`,
and optimizer/CPU AdamW steps. Exceptions are recorded immediately before
re-raising the same exception. Only a real `torch.cuda.OutOfMemoryError` is
classified as such: NCCL CUDA error 2 remains the original exception class.
No traceback, exception text, token content or tensor is stored in the recorder.
The function wrapper's ordinary Python call frame still references its arguments
until the wrapped call returns or raises; this and tracing may perturb lifetime.
Post-return samples are deliberately omitted so telemetry does not hold return
tensors while writing. Per-phase events are capped and the total normal events
capped; error events have their own cap. A missing phase is not evidence it did
not execute. A missing or partial file invalidates the diagnostic.

`memory_stats()` records PyTorch allocated/reserved/active/inactive split bytes,
lifetime peaks, and retry/OOM counters. It does not see NCCL allocations or
all device activity, and never identifies an individual allocation. An
inactive split count alone does not establish fragmentation as the cause. Peak
values are lifetime highs, not isolated stage peaks; CUDA work is asynchronous,
and host timestamps are neither kernel durations nor necessarily comparable
across nodes. No device sync, `mem_get_info`, GPU tensors, CUDA reset, added
collective or GPU observer is introduced. Recording errors never mask training
errors; an unwritable file invalidates the diagnostic.

The launcher refuses anything except a fresh `--memory-diagnostic`,
`--diagnostic-local-output`, `--no-checkpoint`, `--stop-after-step` invocation
without `--resume`. `FLASH_ALLOC_PHASE_OUTPUT` must name a pre-created fresh
node-local `/tmp` directory. `FLASH_ALLOC_PHASE_SHA256` must match the source
file. These checks DO NOT replace cross-rank admission: before any multi-node
run, bind the script hash, arguments, diagnostic config and source snapshot
across WORLD through the existing external admission mechanism. The current
native4k launch admission does not yet bind this wrapper: **do not launch it
until that is implemented and verified**. `finalize_model_grads` instrumentation
assumes the pinned training module assigns its alias to the config; absence of
its event is not proof that finalization did not run. All targets are checked at
install and restored on failure or exit.

Only CPU-mock unit tests have run. No real GPU, FSDP, model, timing, integrity or
performance equivalence has been established; use an independently coordinated
diagnostic only after such checks and after the current MFU run has finished.
