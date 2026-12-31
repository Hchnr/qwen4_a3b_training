# Static expert owners: no-save research only

The 3K research entry can optionally remap expert slots **after verified model
initialization and before FSDP and optimizer construction**. The original router
still selects logical Top-10. The adapter moves the fresh FC1/FC2 expert values
to new physical slots, verifies EDP replica equality, then permutes dispatcher
mask and probability columns together. It does not implement loading, saving,
or migrating an existing optimizer/checkpoint. Known load and save entry points
are blocked during the research run. A collective failure after mutation means
discard the entire model.

`--expert-placement` and `--expert-placement-sha256` on the research launcher
must refer to the same pinned node-local file on both nodes. The candidate is a
complete offline `offline_expert_placement_v1` mapping for 49 named layers,
512 experts and EP8. The launcher compares SHA in both preflight rounds; each
rank hashes the file again at runtime and WORLD validates its mapping digest,
topology and expert metadata. No placement is active by default.

The analysis script reports routing-count balance, not latency or MFU. Its 3K
fit/holdout traces repeat the same source batch and combine two microbatches;
they do not establish generalization to new data.

CPU contracts cover bijections, EP8/EDP2 all-to-all, both zero and nonzero
splits, 49 fake modules including MTP, replica/mapping rejection before mutation,
logical Top-10 and probability gradient. They do **not** validate real TE,
NCCL, MFSDP, a real optimizer, or model output.

`tools/experimental/flash_next_owner_mfsdp_contract.py` is an unrun compact GPU
contract: two nodes, 16 ranks, EP8/EDP2, one synthetic MoE layer with 512
experts, real Top-10, real TE grouped experts, native all-to-all and real
Megatron FSDP v2. It compares A1/A2/B routing, probability, output, input/router
gradients and all reconstructible logical expert gradients with fixed thresholds
(atol 0.003, rtol 0.02 and relative L2 0.01); route masks must be exactly equal.
Missing/ambiguous FSDP shards reject the result. It uses no real data and tests
neither optimizer nor full model, checkpointing, performance or MFU. It must
run only under a two-node device-locking and process-reaping supervisor.

The 16-card candidate requires the GPU contract, actual no-save training A/A/B
checks, and a separate wall-clock/MFU run before any performance claim. A
successful no-save run is not a recoverable production checkpoint.
