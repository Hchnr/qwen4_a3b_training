# GA4 OMP diagnostic final-gate candidate

The opt-in final-gate protocol is ported to the 2K GA4 OMP2/OMP8 diagnostic.
It does not change the dataset, GA, true routing, precision, or the existing
training-period resource monitors. Its final latch and authenticated peer
release can tolerate stale GPU or progress sample files for a bounded period
only after all 16 ranks establish the expected committed final state. Memory
abort, missing identities, an invalid peer release, nonzero child exit, and
unreaped descendants remain failures. A latch is not a completed run.

This addresses an observed 60-step run where the worker's progress observer
and master's GPU observer stopped writing for longer than the supervisor's
30-second threshold, and both supervisors sent TERM. The launcher exit codes
were 143; the original result stays incomplete. A subsequent progress record
contained a GPU-query timeout. This does not prove why the kernel query stalled.

This branch is default-off and has not run on GPUs. Its pinned GA4 bundle was
built from the original baseline manifest, and its data/count admission passed
with `gradient_equivalence: NOT_TESTED`. Local CPU tests exercised the final
gate, mock supervisors, observer cleanup, callback order, bundle pinning, and
OMP preconditions: 42 passed plus 9 subtests. WORLD2 Gloo exercised success,
skips, NaN, pending data and a vanished rank. The imported earlier protocol
was also exercised with two-node WORLD16 CPU fake ranks; this port has not yet
been tested through the actual two-node launcher, GPU/NCCL, FSDP, real CPU
optimizer update, or a real uninterruptible `nvidia-smi` descendant. In
particular, a surviving uninterruptible descendant must report incomplete.

Before any GPU run, rebuild the source-pinned bundle, check both nodes' GA
admission and fresh resource proofs, use a fresh private run identity and an
isolated directory, and independently review/measure the actual launcher,
model gradients, all-rank completion and observer cleanup. Keep the currently
running diagnostics untouched. Do not infer a performance gain from this
shutdown-only experiment.
