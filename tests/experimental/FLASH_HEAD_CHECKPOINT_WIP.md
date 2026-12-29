# Blocked per-head checkpoint experiment

This is an **unwired, default-disabled research fallback**, not a working
training option.  The training entry deliberately rejects
`QWEN_FLASH_CE_HEAD_CHECKPOINT=1`.  Do not remove that gate without validating
parameter identity and versions through the real Megatron FSDP v2 forward,
resharding, shared-head replay, and final gradient synchronization.

The no-save, TP1 diagnostic could eventually checkpoint each complete head
projection plus native chunked CE separately.  Unlike an in-place logits
reuse, it does not overwrite an autograd tensor.  CPU weak-reference and
saved-tensor tests show that the two complete BF16 logits are no longer held
after forward, but during replay each projection is recomputed.  This is not
an assertion about full 180B GPU peak memory or speed.

Each recorded head has actual forward and replay metadata: shape, dtype,
`requires_grad`, `grad_enabled`, and the Megatron recomputation marker.  The
aggregator rejects missing replay, false markers or incompatible metadata.
Replay runs under the pinned MCore activation-recompute and observer-suspension
contexts.  PyTorch CPU/CUDA RNG state is preserved; the Megatron model-parallel
RNG tracker is not separately saved.  The intended non-FP8 head projection is
deterministic in structure, but no claim is made for other backends, FP8 or
stochastic model-parallel RNG consumers.  `torch.compile` is explicitly
rejected pending testing.

## Concrete blocker

`checkpoint_native_head` makes hidden and labels explicit checkpoint inputs,
so normal in-place changes to either trigger PyTorch's version check.  The
shared output-layer parameters are owned by the captured module, not explicit
checkpoint inputs.  In a local BF16 CPU linear+CE example, an in-place update
to one weight element between forward and backward made the original chunked
CE fail its saved-tensor version check, whereas the checkpointed version
continued and produced a different input gradient.  The unit test intentionally
reproduces the latter behavior.  Training ordinarily updates after backward,
but that is not evidence that FSDP rebinds, parameter views and shared module
replay maintain the needed version identity.  Raw pointer or `.data` mutations
are outside ordinary version-counter protections as well.

Passing tests: small CPU tests for shared main/MTP head, masked losses,
BF16 gradients, Adam state, Torch RNG, activation lifetimes, replay audit and
fail-closed entry; a one-process CPU/Gloo test additionally uses pinned native
Megatron CE and checks the MCore replay marker.  No CUDA, NCCL, two-rank
Megatron FSDP v2, full model, data coverage, optimizer trajectory, MFU,
Megatron RNG-tracker or performance validation has been performed.

Before any training experiment, implement and test a reliable identity/version
contract compatible with FSDP re-sharding and two invocations of the shared
head; deliberately perturb parameters and check detection on both ranks.
Verify forward/replay collective order, all masks and gradients, optimizer
state, actual GPU peak, and 16-rank termination.  If those checks require
unsupported storage alias assumptions, leave the gate closed.
