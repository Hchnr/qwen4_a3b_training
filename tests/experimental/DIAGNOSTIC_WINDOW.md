# Experimental diagnostic callback timing

This branch is an isolated experiment; it is not integrated with active training.
Snapshot commit `a210512` copies the manifest-verified `5eotsg54` source and
config files. `snapshot-5eotsg54.sha256` is the original run manifest, which
also lists files outside the copied source/config set.

`--memory-diagnostic-timing` is an extra opt-in on top of fresh no-checkpoint
memory diagnostic and requires node-local output and both existing window
environment variables. Default diagnostic still rejects either variable. A
window needs at least 50 successful steps and another step before the stop;
for a 60-step diagnostic, examples are `6:55` and `10:59`. A diagnostic result
always contains `mfu: null` and incomplete workload geometry. The manager
must contain exactly the pinned manager's registered methods for one guarded
Action callback and one window; all original save prohibitions remain.

The timer starts immediately before the action step-start callback and closes
at the next iteration's start callback, after synchronizing CUDA and WORLD.
Pinned Megatron has already invoked `next_train_iterator` by each callback:
the first measured step's iterator hook is excluded and the following step's
iterator hook is included. The elapsed interval includes barriers and I/O; it
is not the exact full-step wall time or an acceptable MFU result. A rank error
can time out the process group and the claim is not a valid result. A result
is provisional until process exits, session identity and all rank traces are
independently checked; a failure after the closing collective is not covered.

Rank zero publishes on its own node. Other ranks do not read its local path.
Both nodes retain their own rank traces. The existing launcher archives output
using background best-effort copies, so a zero exit does **not** prove recovery.
Do not integrate or run this candidate until two-node local paths, stable
source manifests, hashes, all 16 rank traces and exit statuses are independently
collected and checked. A dedicated checked collection flow, actual native
Action/CLI execution, NCCL and true two-node behavior remain unverified.
Snapshot/source changes require a new reviewed proof binding; do not reuse an
old proof or bypass verification. Timing instrumentation can alter execution
and must have a controlled overhead comparison before performance use.

CPU-only harness (requires a separately obtained pinned callback file):

```sh
PYTHONPATH=src PINNED_CALLBACKS=/path/to/pinned_callbacks.py \
 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
 python tests/experimental/test_diagnostic_window_gloo.py
```

The harness uses actual pinned `CallbackManager`, Gloo WORLD of two CPU ranks,
an Action substitute, a CPU sync substitute, and emulates only the WORLD16
admission check. Rank-local directories are simulated on one host; they do not
prove physical node isolation or actual artifact recovery. It covers manager
order, original save guards, early admission, 50-step closure, a missing next
step, skip, exception, inconsistent session and output collision. It is not a
pytest suite or real Megatron training, and does not establish MFU.
