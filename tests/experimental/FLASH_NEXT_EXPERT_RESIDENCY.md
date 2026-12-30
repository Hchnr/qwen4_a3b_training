# Experimental one-expert-unit BF16 residency

This opt-in candidate has **no GPU, throughput or MFU results**. It applies only
to a fresh no-checkpoint Flash-Next memory diagnostic using WORLD16, EP8/EDP2,
Top-10, GA4, frozen Engram and CPU optimizer. No FP8/FP4 is accepted. The
normal mode is disabled; candidate and reference use the same code with
`QWEN_FLASH_EXPERT_RESIDENCY=hold:N` versus `observe:N`, where N is exactly one
explicit decoder layer in 0–47. It does not select all layers and does not
change routing, parameter update math, gradient finalization or data. These
are implementation intentions; only CPU mocks have been exercised so far.

The selected already-wrapped MFSDP v2 expert unit temporarily retains its
BF16 unsharded weights after forward/backward within one update. Before the
optimizer, the ordinary `finish_grad_sync` path forcibly reshares all FSDP
units, and the wrapper verifies the selected unit is RESTING, its unshard
readiness events are cleared, and all original sharded parameter bindings are
restored. The outer optimizer entry refuses to run without this check; it
checks again after the update. Before every selected unit forward, both BF16
phase events and unsharded bindings are checked. During retained reshard the
unit is still rebound to its original shard and the native all-gather-stream
wait is preserved; cached unshard explicitly rebinds full parameters because
the pinned cached-event fast path otherwise returns before rebinding. Cached
events are rejected if the buffer is missing or marked stale. A failure aborts the job; no
checkpoint, resume, or mid-update recovery is supported. The implementation
uses private pinned MFSDP APIs; it must be reaudited for upstream changes.
WORLD ranks first agree on mode/layer and on one expert unit's metadata; any
rank validation or hook-install failure rejects all ranks. EDP2 group members,
Top-10, dtype, size, delayed weight gradients and existing method overrides are
checked before installation. These checks are not a replacement for true
collective-order and CUDA lifetime validation.

The experiment fails closed unless the nine loaded MFSDP module/group/context,
adapter, finalizer and no-pipeline schedule source files match the pinned
`5c5da125` lifecycle hashes. Static contracts verify that recomputed BF16
`DBuffer` weights do not use the rowwise-only release branch, both phases
reuse one unshard event, `finish_grad_sync` calls each unit's reshard, and the
GA loop finalizes once after all microbatches. The pinned release enqueues on
the all-gather stream after waiting on the current compute stream; the next
root forward orders the all-gather stream behind the current stream, which
the CPU optimizer synchronizes after weight transfers. The runtime assertions
check host-side event inventory and parameter binding, not completion of GPU
events or allocator-stream safety. CUDA tests must still prove those.

The profiler for the previous GA4 run reported rank0 1,406 AllGather kernel
launches under a highly perturbed single-rank Nsight capture. These are not
one-to-one with expert-unit gathers. A typical selected full expert unit has
314,572,800 BF16 elements, about **600 MiB**; its full gather buffer may stay
live across the microbatches, with padding, allocator reuse and concurrent
units affecting the actual peak. EDP2 gives an ideal received payload of
approximately **300 MiB per full gather**. If a unit would otherwise gather
exactly twice per microbatch, four microbatches produce eight gathers and
retaining it could remove up to seven, approximately 2.05 GiB received per
rank per update. That is an arithmetic upper example, not an observation of
actual hook count, a peak-memory guarantee, or a speed prediction. Holding all
49 units would be around 28.7 GiB of full BF16 buffers before extra overhead
and is not this experiment. Current headroom is small and must be measured.

A separately developed residency implementation was measured on an isolated
WORLD2 EP1/DP2 tiny model for two GA4 updates with all prefetch disabled: its
selected-unit method gather counts were 8→1, reductions stayed 4, and recorded
loss/gradient/weight/Adam/router digests matched. Both test ranks exited 0.
That implementation and lifecycle hooks differ from this branch. This is
useful motivation for the experiment only; it does not validate this branch,
prefetch, EP8/EDP2, full-model numerics, or throughput.

Both modes record per-rank JSONL `group_allgather_calls`, reshard/suppression
counts and clean optimizer-boundary checks to node-local diagnostic output.
These count `_allgather_model_weight` method invocations, not NCCL kernel
launches or actual network traffic. Measurement and its overhead must be
compared on identical inputs and source with the same mode-specific gate.

Minimum experiment sequence, with unique scratch paths, source manifests,
provenance, rank/device locks, host memory and GPU memory/allocator monitors:

1. Run ordinary CPU tests and WORLD2 Gloo failure/rollback checks; ensure the
   disabled default leaves model/optimizer unmodified.
2. After GPU resources are released, run a real two-GPU BF16 Megatron FSDP v2
   reference/hold tiny model with actual EDP2, GA4, native checkpoint replay,
   layer-specific expert units and the same 13-QSA/visual/MTP objective. Verify
   source identity, multiple updates, loss, gradients, BF16 parameter shards,
   FP32 optimizer master/m/v/step, clean bindings and method gather counts;
   compare same-source observe/hold and at least observe/observe A/A.
3. Repeat the above on WORLD16 EP8/EDP2 with identical Top-10, all 16 rank
   checks, deliberate rank failure and resource cleanup. The tiny test is not
   evidence of real 180B memory or throughput.
4. Only if successful and after independent 16-GPU source/data/proof and
   resource preflight, run a short real 180B no-save observe/hold diagnostic
   with a single explicitly named expert unit. Inspect allocated/reserved,
   allocation retries, NVML, router/gradient telemetry, group gather counts,
   and loss. Then measure the standard 50-step synchronized effective-token
   and conditional MFU window, with an A/A run and identical workloads.
   Abort and preserve evidence on OOM, incomplete sync, stale weights or
   correctness failure; do not increase the number of held layers in place.
5. Production use additionally requires verified checkpoint/resume and
   release paths. Until then this remains a fresh diagnostic only.
