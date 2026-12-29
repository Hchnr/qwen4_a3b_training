# CUDA allocator audit for fixed-context diagnostics

Opt-in only: `flash_cuda_allocator_audit = true`. The entry point requires a
fresh, node-local, no-checkpoint Flash-Next Megatron FSDP v2 diagnostic. The
provided `flash_next_16gpu_2k_ga4_allocator_diagnostic.toml` inherits the
original serial GA4 baseline; it does not enable optimizer overlap or modify
sequence length. For a 4K or prefetch experiment, create a separate config and
run with its own proof/source binding and data admission. Do not inject the
option into the strict uninstrumented A/A run.

On each rank, the callback writes local `cuda_allocator_audit/rank_NNNNN.jsonl`
at the beginning and end of each optimizer step. It samples
`torch.cuda.memory_stats(torch.cuda.current_device())`:

- current allocated and reserved bytes;
- allocated and reserved **lifetime** peaks since the last external reset;
- cumulative `num_alloc_retries` and `num_ooms`;
- changes from the previous completed step to the next begin, from begin to end,
  and from one completed-step end to the next completed-step end.

Current byte deltas may legitimately be negative. If a cumulative counter or
peak decreases between adjacent observations, its delta is `null` and its name
is included in the corresponding `decreased_*` list. This detects an observed
decrease, not every external reset: a reset followed by growth above the prior
sample before the next observation can be missed. The recorder never resets
stats. A reset seen at an intermediate begin is also marked in the end-to-end
delta even if the value has recovered by step end. A lifetime peak is not the per-step peak; if an earlier step set the
high-water mark, later per-step maxima are unknown. The counters are allocator
retries and OOMs, not NVML total memory or all possible failure types.

The code does not call `torch.cuda.synchronize`, reset CUDA stats or add a
collective; an existing MFU runtime audit may independently synchronize.
`memory_stats` takes allocator-side locks and each record writes a node-local
file, so overhead and perturbation must still be measured. The begin sample is
before staged data preparation and MFU start; end is after optimizer update and
an optional existing MFU stop, but before callback's later auditing and trace
writes. Monotonic clocks are node-local; wall time is recorded to aid alignment,
not to assume cross-node clock synchronization.

An OOM or crash before a matching end leaves the begin record without an end;
never interpret that as zero retries or zero OOM. A rank-local stats/file error
raises, leaving the distributed diagnostic to the existing peer/supervisor
failure controls; no additional WORLD synchronization is introduced solely for
telemetry. Run integrity checks must verify all expected rank/step begin/end
pairs and preserve unmatched or partial output as failure evidence.

Unit tests use CPU mock stats and explicitly fail if `torch.cuda.synchronize`
is invoked. No real CUDA allocator, FSDP, 4K model, or performance run has yet
been tested on this branch.
