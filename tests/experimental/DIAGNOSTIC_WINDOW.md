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
The import proof binds its recorded independent-audit source snapshot and
assets. The live replay additionally compares five replay-related source files,
package versions and the FLA setting with that snapshot. It does **not** compare
the live `train.py`, `memory_diagnostic.py` or `mfu_window.py` with that proof;
changing those files alone does not automatically reject an old proof. The
live full-source hash provides WORLD-rank consistency, not an independent
binding to the proof. This candidate therefore needs an independent review and
a separately enforced audit binding to the exact modified runtime and recipe
before any use; neither is implemented here. Retain all existing proof, shard,
metadata and live replay checks. Timing instrumentation can alter execution
and needs a controlled overhead comparison before performance use.

## GA4 configuration

`configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml`
only changes global batch from 16 to 64 against the 60-step diagnostic.
With WORLD16, TP=PP=CP=1 and microbatch 1, gradient accumulation is 4 instead
of 1. Sequence length remains 2048 with packing and fixed padding. Learning
rate remains `1e-5`, minimum `1e-6`, warmup 0 and decay horizon 60 optimizer
updates; there is no automatic LR scaling in this change. Each optimizer update
aggregates four times the microbatches, so the gradient/noise and clipping
behavior can change. Sixty updates process 3,840 packed sequences instead of
960, subject to successful execution; the LR schedule traverses the same
update count over four times as many sequences. This is a distinct optimization
recipe, not an equivalent continuation or quality comparison. Its real memory,
throughput, loss and numerical behavior are untested.

The config loader comparison found exactly one resolved-settings difference:
`train.global_batch_size=16→64`; WORLD16 loader results are DP16 and GA1→GA4.
The GA4 settings fingerprint is
`3ff089dd20b9476879b7b55d7d1939a521477ede2bbcce4308bd110e1e84a780`.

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
