# Static expert placement: experiment boundary

This branch is an isolated prototype, never installed by the normal recipe.
It accepts a per-layer permutation from a separate trace-driven planner, moves
semantic expert parameters to new physical EP owners, then permutes the router's
dense probability/mask columns **after** the original top-k selection. The
router weight and selection remain semantic. The two Gloo EP2/EDP2 groups and
toy forward/backward have been tested; actual Megatron MoE/FSDP, GPU, NCCL,
initialization, recovery and performance have not.

## Fresh diagnostic integration point

The builder runs `pre_wrap_hooks` before device/mixed-precision/FSDP wrapping;
its setup function constructs the optimizer after the wrapped model is built.
In `prepare_flash_next_fsdp_model`, `replay_verified_fresh_init` strictly loads
and compares all original HF weights, and only then calls `prepare_fsdp_model`.
The intended injection point is after the verified replay and before returning
from the same pre-wrap hook, while `init` has been set to None. Inserting a
separate hook *before* replay would be undone by the load; inserting before
verification would invalidate the original-byte comparison. Confirm actual
parameter device and stream at this point on both nodes; do not assume normal
CUDA allocation order from the legacy non-builder path.

An eventual installer must preflight the entire ordered 48 trunk + one MTP layer
inventory, mapping SHA, EP memberships, per-layer topology, unique weight
storage, complete per-expert fc1/fc2 parameter shapes and BF16 dtype on all
WORLD ranks before modifying anything. It must ensure both EDP replicas use the
same semantic-to-physical mapping, and register the route hook after migration,
before FSDP and optimizer construction. Alltoall's dense probabilities and bool
map are the only supported route layout in this branch. The existing router
metrics callback is registered later, so a hook installed at pre-wrap would
report physical expert IDs; record both mapping and digest with that trace.
Recheck the exact wrapped call and hook ordering under real Megatron FSDP.

## Memory, stream and failure semantics

`redistribute_experts` creates separate send and receive tensors for one
parameter group at a time and synchronizes CUDA before returning from a layer.
The actual rank-0 baseline parameter inventory records fc1=3,276,800 and
fc2=1,638,400 BF16 values per expert, 64 experts/rank. Temporary send+receive
allocation is therefore **800 MiB for fc1**, then **400 MiB for fc2**, per
rank, excluding NCCL, fragmentation, and existing parameters. It is not a
measured memory peak or proof of capacity. Original local parameters stay live
until copy-back. Do not use the earlier steady-state FSDP memory measurement to
infer pre-wrap headroom. Measure NVML, allocator allocated/reserved and host
memory through an isolated tiny NCCL test, followed by admission on both nodes.

The default `all_to_all_single` and subsequent `copy_` calls are submitted by
PyTorch on the current stream; the prototype explicitly calls device synchronize
before returning. CUDA stream ordering, zero-sized splits, NCCL asynchronous
errors, both-node timeouts and actual TE/FSDP parameter lifetimes remain to be
validated. Every rank enters WORLD preflight and EP collectives in the same
layer/parameter order. A post-preflight OOM, process failure or collective
failure may leave some weights already moved: mark the run failed, abandon all
weights, stop only its processes and replay the verified import from scratch.

Dense-column reindexing additionally allocates an output probability matrix and
boolean matrix for every routed layer on every forward, including recompute.
Its memory, two-kernel overhead and effects on torch.compile are unmeasured.
The semantic top-k itself occurs before this reindexing; floating reductions
can nevertheless differ by physical ordering, so compare realistic tolerances,
loss, gradients and updates rather than promise bitwise identity.

## Checkpoints and next tests

Parameter names continue to represent physical slots. No placement metadata,
reverse HF export, native checkpoint transform or optimizer state migration is
implemented. Therefore this candidate must only be used in an explicitly
non-resumable `--memory-diagnostic --no-checkpoint` run with save, resume,
export and completion paths blocked. Merely claiming no-save in a config is not
a sufficient implementation of that guard. Never load an old checkpoint after
permutation or save a permuted model using the original checkpoint mapping.

Before a full 180B comparison, test: real pinned Megatron MoE router/dispatcher
with TE expert module and real top-10 (including tie/zero routes), BF16
forward/backward, CPU/Gloo and CUDA/NCCL EP8/EDP2 with two replica groups,
model/FSDP gradient and optimizer state equivalence, recompute replay, per-rank
failure propagation, fixed-input timing and temporary memory. Compare a fresh
same-recipe no-checkpoint baseline with identical data and audit settings; report
MFU using actual trace and wall time. A placement fitted to a small repeated
window can become stale; the planner's held-out load ratios are neither latency
nor throughput measurements.
