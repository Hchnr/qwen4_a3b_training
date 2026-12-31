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
Megatron FSDP v2. It compares A1/A2 and two nontrivial layouts (including zero
split all-to-all) for routing, probability, output, input/router
gradients and all reconstructible logical expert gradients with fixed thresholds
(atol 0.003, rtol 0.02 and relative L2 0.01); route masks must be exactly equal.
Missing/ambiguous FSDP shards reject the result. It uses no real data and tests
neither optimizer nor full model, checkpointing, performance or MFU. It must
run only under a two-node device-locking and process-reaping supervisor.

`tools.experimental.owner_contract_guard.node_guard` is a dedicated two-node
supervisor for that synthetic contract. It owns all eight local devices, holds
the existing per-device/pair cooperative locks through ECHILD, checks local GPU
occupancy and host resources, authenticates matching node identity and watches
the peer while torchrun is active. Each rank must emit a private PASS report;
only both zero exits and ECHILD permit a guard PASS. It never starts the 3K
training entry. Cooperative locks cannot exclude a nonparticipating task.

After both nodes are idle, prepare a fresh identical session ID on each node
and invoke `tools.experimental.owner_contract_guard.make_identity` with the
node-local bundle root, its `tools/experimental/owner_contract_guard/contract_config.json`,
pinned interpreter, Megatron root and toolchain paths. The script hashes source,
runtime and toolchain, performs a CPU-only driver syntax check and creates one
private identity; compare both identities before proceeding. Its runtime
inventory can perform substantial shared-storage I/O, so do not overlap it with
another performance measurement. Create a fresh common private 0600 peer token
and independent output directory names; authenticate both nodes through the
guard using the same identity and token. No token or identity is pre-created by
the bundle builder. The guard and worker remain untested on a real EP8 GPU job.

The 16-card candidate requires the GPU contract, actual no-save training A/A/B
checks, and a separate wall-clock/MFU run before any performance claim. A
successful no-save run is not a recoverable production checkpoint.
