# Static expert placement: CPU reference only

The module `qwen_sft.megatron.flash_next.expert_placement_reference` is an unwired CPU-only mathematical reference. It neither changes model construction nor enables a training option. It cannot load or save a native Megatron checkpoint, move actual EP/EDP parameter shards, or migrate a distributed optimizer. Its tensor methods intentionally reject non-CPU tensors.

`ExpertPlacement.logical_by_physical[p]` identifies the logical expert assigned to physical slot `p`. Each contiguous block of `experts / EP` physical slots belongs to one EP rank. The inverse is validated and used when reconstructing logical tensors. `PlacementBook` validates a complete ordered layer list, the owner count and per-owner size, and each exact permutation; its digest covers the canonical ordered mapping and topology, not the source dataset or the provenance of its inputs.

The reference computes logical top-k before mapping. It reorders both the full-width floating probabilities and the boolean routing map by `logical_by_physical` without detaching the probabilities, and applies the same mapping to full expert-indexed parameter, gradient and moment tensors. Only finite probabilities, exactly top-k non-dropped assignments and zeros outside the routing map are accepted. The module does not install the mapping at a Megatron routing hook or in a checkpoint loader.

The provided offline candidate for 48 trunk layers plus `mtp.0`, 512 experts, EP8 and 64 experts per rank validates to mapping SHA256 `cd7c9bee44b9fb4287f9ddd147fcf3282b0cf04ed340002c73c0670824302df3`. Its offline router counts include physical padded positions and are not measured speedup, training correctness, or evidence of generalization.

## Required integration work

- Megatron `BaseMoELayer` currently assigns a contiguous physical expert range per EP rank. `MoEAlltoAllTokenDispatcher` requires that contiguous range and partitions the full routing map by it. A candidate adapter would need to map the router's logical outputs *after* its top-k decision and before dispatcher preprocessing. Router metrics, auxiliary state and replay must retain logical IDs. Dense column reordering adds work and requires measurement. Compact-index/flex dispatch and unsupported routing variants must fail closed.
- Both FC1 and FC2 weights must follow the same per-layer placement. Initial import, native Megatron state keys, TE grouped-linear shard factories and `_extra_state`, expert-to-owner assignment, and both EDP replicas must remain consistent. Physical owner remapping cannot be implemented by editing only `local_expert_indices`.
- MFSDP wraps and shards parameter, gradient and optimizer storage. Any migration of an existing run must explicitly remap the actual shards of parameters, gradients, FP32 master weights, Adam moments, step counters, and associated metadata. A full logical-tensor reorder is not a distributed checkpoint conversion. Until an independently verified round trip exists, any experimental integration must explicitly prohibit checkpoint save/resume and cannot claim recoverability.
- Before any real-model run, test a small genuine Megatron MFSDP/EP model with A/A baselines and a nontrivial placement B: logical top-k and expert outputs, loss, input/router/expert gradients, EDP consistency, weight and Adam moment updates over multiple steps. Cover each of 48 trunk layers and MTP mapping, and bound BF16 changes against measured A/A noise. Checkpoint and optimizer save/load round trips are separate requirements before enabling them. Measure actual step time, communication and effective MFU; offline load ratios are not throughput.

## CPU contract

Run `PYTHONPATH=src python -m unittest discover -s tests/unit -p test_flash_next_expert_placement_reference.py -v`. Seven tests cover malformed layouts, layer order, balanced owners, inverse mapping, dense Top-10 routing checks, a tie counterexample, and synthetic float64 A/A/B output, gradients and Adam updates. An additional full in-memory Adam-state reorder checks a third update. This does not exercise BF16, distributed collectives, real MFSDP/TE storage, production checkpoints or 180B throughput.

## Local WORLD4 Gloo contract

`CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:. python tests/contract/owner_placement_gloo_runner.py`
runs four local CPU ranks with 16 synthetic experts and real variable-size,
autograd-aware Gloo all-to-all dispatch and return. The test computes logical
Top-10 first, maps both assignments and probabilities to contiguous physical
owners, and restores logical expert order for comparison. It uses a full,
independently evaluated logical reference on every rank and a fixed float64
`rtol=atol=1e-10` threshold; no tolerance is selected after the result.

Three input scenarios cover unequal token counts and an empty source rank,
tied Top-10 logits with an owner that receives no assignments in either
placement, and a globally empty input. Each scenario performs two optimizer
updates for contiguous A, repeated A, and permuted B. A/A route, output,
input and router gradients, all logical expert gradients and weights, and
AdamW first/second moments are required to match exactly; A/B and each arm
against the logical reference must meet the fixed tolerance. Router gradients
are summed across the four replicated ranks before the optimizer update.
The globally empty case tests collective and zero-gradient behavior only;
it is not a valid real training step.

The runner separately injects a rank-2 exception while peers participate in a
collective, and requires a nonzero launcher exit and `ECHILD` after local
process-tree cleanup. On 2026-12-30 both a normal run and the injected-failure
run met these conditions in the control container; the original seven CPU
reference tests also passed. This is not a real Megatron dispatcher, NCCL,
BF16, GPU, MFSDP, EDP replication, TE extra-state, distributed checkpoint,
actual model output, performance, or MFU result.
