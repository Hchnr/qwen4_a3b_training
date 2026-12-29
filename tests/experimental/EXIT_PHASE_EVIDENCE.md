# Experimental end-of-training phase evidence

The 5eotsg54 observer stopped producing samples during shutdown after the
rank-local final step. Both launchers eventually returned 143; the final step
is not evidence of successful process exit. The `torchrun` identity in the
supervisor is actually the outer `timeout` PID. The marker proposed here is
**not completion, success, a checkpoint, or a change to exit status**.

With the explicit `--diagnostic-exit-grace` and a fresh 32-hex
`QWEN_DIAGNOSTIC_EXIT_RUN_ID`, fresh no-save node-local diagnostic runs perform
an additional WORLD16 `all_gather_object` at the end of `on_train_end`, after
the guarded Action callback. Each rank must report its rank, local rank,
hostname, PID/starttime, matching run ID and fully committed target loader
step with no pending microbatches. The reports are validated as rank 0..15,
two distinct hosts with 8 ranks apiece, and all target iterations equal.
Each node's local rank 0 writes `exit_phase_world16.json` exclusively, through
a fully fsynced temporary file and atomic hard link. Failure to reach or
validate the collective produces no authorized phase marker on that node.

The extra collective changes timing and can itself fail or hang if a peer
fails; the existing launcher timeout remains necessary. The marker only says
all participants entered this callback, while native final barriers and
shutdown still follow. It does not prove that all ranks actually exited or
that subsequent cleanup succeeded. No same-UID adversary resistance is claimed.
Existing proof binds neither this changed live source nor its recipe; a new
explicit, independently reviewed runtime binding is needed before use.

The companion supervisor experiment must independently bind all local rank
identities to a previously observed, trusted target process tree, verify the
record and attempt identity, preserve memory-abort precedence and use a strict
bounded shutdown deadline. It must preserve the authoritative wrapper and peer
exit codes, failing closed if rank registration or identity cannot be proven.
That supervisor and launcher wiring are not implemented in this tree. This
prototype is therefore **not ready to run**.

`PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tests/experimental/test_exit_phase_mock.py` runs four CPU/mock tests;
they do not launch a real 16-rank process group, Action callback, NCCL, GPU or
the training launcher. Unit logs and the fixed callback harness belong to the
associated isolated experiment. No running or shared source is changed.
