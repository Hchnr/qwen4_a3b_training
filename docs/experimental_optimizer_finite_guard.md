# Experimental optimizer finite guard

These experiments are not connected to the training recipe. Their purpose is to
examine the control flow of the pinned Megatron optimizer at `5c5da125`. The
single-optimizer wrapper preserves the native `MixedPrecisionOptimizer.step`
call sequence and requires a completed prepare, overall norm check, separate
norm checks, and clipping before an optimizer update. It compares finite norm
values across WORLD ranks, synchronizes a prepare-time `found_inf` skip, and
poisons the local optimizer on errors. Poisoned state cannot be saved or reused.

The chain experiment wraps the pinned `FullyShardedChainedOptimizer`, retains
its native norm and clipping dispatch, and checks overall and separate norms
before authorizing any child. Real multi-child use is disabled: only explicitly
marked Gloo CPU test doubles can exercise that branch. The mock protocol checks
stable child identities and records a stage after each child. A child failure
can occur after a previous child or another rank has updated; this is partial
state, not a rollback. The entire job must exit and restart from a complete
checkpoint. A fresh process is also required after other guarded errors.
The wrappers reject checkpoint access while their step is active. This is not
a thread-safe transaction: direct access to a wrapped child or concurrent
calls that bypass the wrapper are not controlled and must be prevented by any
future integration.

The pinned FSDP v2 optimizer sets `requires_individual_grad_stats=True` and its
own norm method reads DTensor layout. The tests use the real pinned top-level
single and chain methods with CPU gradient, norm, clipping and child doubles;
they do not validate that GPU FSDP norm implementation or the pinned CUDA fused
kernels. The chain's shared-group route is tested solely with doubles; the
actual configured topology, identity mapping and process-group membership need
separate verification. Two-rank Gloo tests cover normal update, clipping,
rank-local found-inf skip, NaN and infinity in overall or separate norms,
rank disagreement, explicit multi-child rejection, out-of-order calls, and
injected update failure/poison. This is not an end-to-end training or DCP test.

Both wrappers assume every live rank enters the same stages and compatible
native collectives in the same order. An inner collective, a dead rank, a
killed process, or an NCCL failure can still block peers; only an external
launcher timeout and job termination can handle that class of failure. The
single wrapper requires an explicit declaration that inner collective ordering
has been audited; the CPU double itself uses Gloo all-reduces, so its test flag
does not establish the real optimizer's collective ordering. The current
integration has not established that ordering and must not use the
wrapper yet. The experiment also rejects DSA split clipping, finite skip
thresholds, zero-count logging, and other unverified modes. It performs extra
WORLD collectives and host synchronization, and its performance is unmeasured.

Run the contract with the pinned Megatron checkout on `PYTHONPATH`:
`python -m pytest -q tests/contract/test_experimental_chain_guard.py`.
