# Flash-Next MFSDP v2 prefetch experiment

This is an opt-in diagnostic candidate, not a measured throughput improvement.
The default `flash_fsdp_prefetch_elements = None` is unchanged and preserves
existing settings fingerprints. Explicitly set a nonnegative integer to pass
`suggested_communication_unit_size` to the pinned Megatron FSDP v2 adapter.
The value is **parameter elements**, not bytes, a memory allocation limit, or
the number of units. A value of 0 disables successor prefetch. `None` prefetches
one successor after the recorded first iteration. Positive values repeatedly
enqueue complete successors until the running budget is exhausted; one entire
successor can cross the target, and an already-gathered successor or a repeated
execution event can affect the effective lookahead. The same budget applies to
forward and backward. No overlap/throughput claim follows from the config.

The exact pre-wrap rank-0 trainable parameter inventory of GA4 has 48 decoder
layers, each with 314,572,800 routed-expert BF16 parameter elements (600 MiB of
full weights) plus 70,884,608–110,236,384 other elements (135–210 MiB if
estimated at two bytes per element; individual nonexpert dtypes may vary). The MTP
expert has the same element count. With the pinned collector's expert/layer
units, this estimates the size of common units; it does not establish runtime
execution order, simultaneous liveness, allocator peak or communication volume.
The separate input embedding and output head each contain 635,699,200 elements
(1.184 GiB BF16); both are outside selected decoder/vision/MTP layer units and
are owned by the root under the pinned collector, so its owned weights are at
least 2.368 GiB before other root-owned parameters. Host Engram table is a
buffer outside FSDP ownership and excluded. A root unit can therefore exceed a
positive budget by a large amount. These figures are shape-derived, not proof
that additional storage of exactly this size is materialized.

Suggested independent experiments (each fresh, no-save, same data and audit):

- `0`: disable prefetch to establish its causal contribution and memory cost.
- `128000000`: a small positive budget; one 314.6M expert successor already
  exceeds it, whereas several smaller units may fit or be partly overshot.
- `350000000`: if the recorded order happens to have an expert successor and
  then a nonexpert decoder unit, their combined 385–425M elements can be
  scheduled. That ordering, extra liveness, and net benefit are not proven.

The candidate TOMLs inherit the original GA4 serial 3 GiB optimizer baseline;
they do not switch on CPU optimizer overlap. Before comparing real 180B runs,
perform CPU/tiny GPU correctness tests, check WORLD16/EP8/EDP2 and 4-microbatch
accumulation, checkpoint replay hook ordering, and verify new recipe/proof and
full input identity. Rank-local GPU `allocated`, `reserved`, allocator retry,
NVML and cgroup pressure must be tracked, especially the root unit and the
high-water mark; `reserved` includes reusable cached blocks and cannot prove
that the new configuration fits or fails. A recorded execution trace includes
recomputed forward hooks, so a changed hook sequence must fail instead of
silently using the old order.

The prior GA4 archive does not expose the actual FSDP execution order. The
separate `flash_next_16gpu_2k_ga4_fsdp_order_diagnostic.toml` enables a one-shot
order snapshot at the end of the first successful update, after the native
context finishes recording. It writes `fsdp_execution_order/rank_NNNNN.json`
under each node's local diagnostic output, with module names, event types, and
full parameter element counts for each recorded hook. It reads Python metadata
without calling CUDA or consuming the scheduler cursor; first-step file writes
and the WORLD failure check still disturb timing. The entry point rejects this
option outside a fresh node-local no-checkpoint diagnostic. The snapshot helper
and callback include failure-propagation tests; actual WORLD16/FSDP capture has
not yet been run. The result is not a CUDA timeline, allocator peak, or proof
of communication overlap. Use original GA4 code for any strict A/A numeric
comparison: this instrumentation changes the source snapshot and introduces
additional first-step synchronization.

At steady state use Nsight on a controlled subset: compare NCCL all-gather and
reduce-scatter execution against actual compute intervals, GPU stream waits and
peak allocated memory. The adapter uses separate all-gather and reduction CUDA
streams already, while `ddp.overlap_param_gather` and `overlap_grad_reduce`
control legacy paths and do not gate v2's pre-hook prefetch or post-accumulate
reduction. Separate streams/overlap of rectangles does not prove hidden
communication latency or critical-path improvement. Source and dataset snapshot
hashes and profiler overhead must be recorded, and MFU must be computed from a
matching unsampled or audited controlled run.

After a complete WORLD snapshot, compare all node-local files offline:

```
python tools/flash_next_fsdp_order_compare.py /path/to/copied/rank_*.json > order-comparison.json
```

The tool rejects missing or duplicate ranks, reports the first sequence mismatch
against rank 0, and reproduces the pinned scheduler's non-wrapping whole-unit
lookahead arithmetic for `None`, 0, 128M, and 350M element budgets. These numbers
are scheduled event element sums, not allocated bytes, communication traffic,
stream overlap, or measured speed. Matching full traces cannot prove collective
compatibility or all later execution paths; differences between ranks may involve
independent process groups and are not by themselves proof of deadlock. Validate
group-specific collective ordering and real allocator peaks separately.
