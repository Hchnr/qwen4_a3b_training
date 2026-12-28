# Qwen3.5-9B: distribution options, 2026-12-29

Read-only assessment; no GPU test or training result was produced. The
comparison is the 16,128-token, full multimodal BF16 SFT run, GBS32/MBS1,
FSDP2 DP8/GA4, with 46.0501% effective MFU after the vision stem FLOPs
correction, 7.15290 s/step, and 72.153/75.541 GiB allocated/reserved peak.
That result is a performance screening result: the run had one rank-7
allocation retry, and full-model numerical equivalence of the four retained
attention projections remains open. Same useful work at 50% would need about
6.58784 s/step, or 0.56506 s less. It is not evidence that any candidate
below reaches that target. See `plans/v0.0.3_qwen35/bf16_50_1228.md` lines
6–14 and 30 in the shared repository; plans are intentionally not committed.

## TP2 + DP4 FSDP2

Not currently supported: `src/qwen_sft/config.py` rejects TP != 1 with native
Torch FSDP2. The FlashQLA path, packed CUDA GDN convolution, vision balancing,
masked head and other selected features also guard TP1. For instance,
`gdn_flashqla.py` validates 16 Q/K and 32 V heads, which would need a new
sharded-head contract. Changing a guard alone does not implement TP2. The
existing FlashQLA kernel, FSDP units, checkpoint loading, tensor layouts,
vision/data distribution and gradient normalization would all need an audit.

Preserving 32 full samples per optimizer update would mean DP4 and GA8 instead
of DP8/GA4, with each TP pair seeing the same packed sample, image metadata,
labels and positions. Within a pair, TP GDN states and output projections,
vision and the full-vocabulary loss must preserve the original semantics;
input ordering and sum order change, so compare losses and gradients numerically,
not by assuming bitwise identity. GPU Adam, full-parameter updates, all effective
tokens, no FP8 and no truncation remain requirements. Per rank, the number of
microbatches doubles; TP shrinks per-rank GEMM dimensions and adds collectives.
The combined overlap, memory and runtime are unknown. The old 15.38% TP2/SP
result in `report_v1_1228.md` used CPU offload and a different model recipe;
it cannot predict current TP2 performance. This is a significant new port,
not a quick configuration test.

## Single-node HSDP 2×4

Also not a supported Qwen3.5 switch: `config.py` admits the hybrid setting only
for Qwen4, and `_torch_fsdp2_node_mesh` in `src/qwen_sft/megatron/fsdp.py`
requires multiple complete nodes and matching EP topology. A single-node
2×4 mesh and Qwen3.5 wrapping/optimizer integration need to be implemented.
Logical data parallelism remains 8, so GA remains 4; shard groups have four
ranks, while replicas need the final cross-replica reduction. Existing Qwen4
code delays cross-replica all-reduce until the final microbatch and excludes
replicated coordinates when calculating global gradient norm. Both behaviors,
token-count normalization and checkpoint/optimizer state ownership must be
validated for a new mixed-mesh implementation.

The bytewise initialization audit counted 18,819,627,488 BF16 parameter bytes,
so approximately 9.410 billion elements. For an illustrative full-model
2×4 HSDP instead of FSDP8, the *persistent sharded* BF16 model parameters,
BF16 exact-master remainders and two FP32 Adam moments total 12 bytes/element;
replicating each shard twice adds `P*12*(1/4-1/8)` = **13.15 GiB/rank**.
If sharded FP32 gradients for all parameters are simultaneously resident,
they add another `P*4*(1/4-1/8)` = **4.38 GiB/rank**. This is an accounting
estimate, not a measured peak: sharding granularity, BF16 versus FP32 gradient
storage, padding, optimizer setup, temporary all-gathers and tensor lifetimes
change actual peak. On top of the 71–72 GiB allocated measured candidates,
full HSDP is very likely to exceed device capacity. An older 4-rank
forward-reshard experiment OOMed at first all-gather; that is a different
mechanism and does not constitute a direct HSDP experiment.

A technically conceivable smaller experiment is 2–4 selected FFN units on
2×4 HSDP with the remaining modules and the head on DP8. One language FFN
has approximately `3*4096*12288` weights; the same persistent accounting
predicts **216 MiB/rank per FFN**, or **0.84 GiB for four**, excluding grads,
communication workspace and interactions. Do not assume FSDP2, optimizer,
checkpoint, normalizer or gradient norm supports this mixed mesh unmodified:
validate the actual DTensor placements. Only switch the selected units'
`set_requires_all_reduce(final, recurse=False)` so the rest retain FSDP8
semantics. Validate two-/four-rank local module forward, all gradient shards,
unequal valid-token counts, clipping, GA4 and multiple FP32-master Adam steps;
then audit data fingerprints and memory/communication in the complete model.
Changing synchronization order can cause small floating-point differences.
Benefit is unmeasured and unlikely on its own to close 0.565 s/step.

## Parameter grouping and overlap

Do not repeat the existing mixer+FFN sibling group: two-rank BF16/Gloo tests
showed RS deferred until the root callback and long-lived full parameter and
gradient materialization. Grouping only retained FFNs retained timely RS,
but the measured bandwidth-based estimate was only 10–25 ms/step. A former
whole-vision-root group OOMed; whole-model NCCL copy-engine AG OOMed and its
narrow decoder attempt stalled. Direct FC2 AG on eight layers made the full
run slower (44.869% baseline vs 44.734%). Refer to `bf16_50_1228.md` lines
71, 75, 83, 87 and 143 for run details.

An earlier, different 16,128-token trace reported 0.106–0.194 s/step exposed
communication and 0.287–0.346 s/step idle across ranks 0 and 6. These are
per-rank sampled intervals, not the present 46.05% recipe nor additive
end-to-end savings; some idle is scheduling or load skew, and hidden NCCL may
still contend with computation. Current evidence does not establish a
communication-only route to the full 0.565 s improvement. Obtain a paired
rank 0/rank 6 trace on the current exact recipe before prioritizing new
collective grouping, and assess per-rank launch, network/computation overlap,
peak allocation and complete effective-token MFU rather than kernel sums.
