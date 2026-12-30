# Optional torchrun signal-provenance guard

This is an experimental, default-off diagnostic runner. It traces only the torchrun agent **leader thread**, not its other threads, ranks or syscalls. It is not a training recipe, performance optimization, or proof of the source of previous SIGTERMs.

When `QWEN_FLASH_TRACE_TORCHRUN_SIGNALS=1`, `runtime_guard.py` requires an owner-controlled executable `signal_trace_proxy` next to the guard and an exact `signal_tracer_sha256` in the guard config. The experimental `make_guard_config.py` only adds that field when both `QWEN_FLASH_TRACE_TORCHRUN_SIGNALS=1` and the matching `QWEN_FLASH_SIGNAL_TRACER_SHA256` are set, and validates the executable before writing the exclusive config. It rejects missing, writable-by-others, or unpinned binaries before launching ranks. The guard creates a private socketpair and an exclusive mode-0600 node-local event file, then launches the proxy. The proxy forks a `PTRACE_TRACEME` child and stops it before execution; through the socket it reports the child's PID. The guard checks proxy and child parent identities, process start times and trace-stop state, pins pidfds, then sends GO. It still verifies each rank's `SO_PEERCRED`, token, mode, unique local rank, parent = **real torchrun**, and rank starttime. The original non-traced mode remains default.

The proxy records `start`, signal-delivery, and `exit` JSON lines for the leader thread with monotonic and wall timestamps. Signals directed to another torchrun thread may not be recorded, including process-directed signals that the kernel delivers to a nonleader thread. A CPU negative-control test explicitly sends SIGTERM to a nonleader; the Python main-thread handler exits 42 while the trace contains no signal event. Thus an exit code, including an ordinary nonzero code, cannot establish that no signal was delivered. `result.json` explicitly records `signal_trace_coverage_complete=false`. For SI_USER, SI_QUEUE and SI_TKILL, a positive sender PID and UID are recorded as known; kernel or namespace-invisible senders are marked unknown. It forwards each catchable delivery signal unchanged with `PTRACE_CONT`. SIGKILL cannot produce sender provenance here; a signaled exit is reported without fabricating a sender. An unsupported ptrace group-stop or event/log/clock failure terminates the tracee and returns failure. `PTRACE_O_EXITKILL` makes tracer death kill the traced agent; the guard's subreaper/pidfd drain then reaps the entire job. Logs omit commands, rank data, and authentication material.

On normal traced exit, the guard requires a matching start and successful exit record; a nonzero tracer, identity mismatch, absent log, failure to write, or surviving descendants prevents clean success. The guard unblocks stop signals after pinning the proxy, including while the bounded identity handshake is in progress. These measures do not guarantee source attribution when the proxy or guard itself receives a signal, when SIGKILL is used, when the sender lies outside the PID namespace, or when kernel policy withholds details. The extra process and ptrace signal-delivery stops can perturb scheduling; each observed signal also causes a log fsync, so frequent signals such as SIGCHLD can add additional overhead, especially at shutdown. Do not use traced timing as production MFU without an independent untraced measurement.

CPU contracts:

```bash
python -m unittest discover -s tests/unit -p 'test_flash*signal*.py' -v
/shared/path/to/pinned/venv/bin/python tests/experimental/signal_trace_contract/run_contract.py \
  --backend gloo --out /tmp/flash-signal-trace-gloo-unique
```

The first suite covers sender detection/forwarding, SIGKILL without invented provenance, the nonleader-thread missed-signal counterexample, proxy death, pending guard termination, forged and non-direct parents, pinned-binary validation, fail-closed logging, and cleanup. The second runs actual WORLD2 torchrun with Gloo, checks that baseline and traced rank collective results match and that ranks themselves have `TracerPid=0`, then injects SIGTERM into the pinned torchrun and validates the sender and guard cleanup. Outputs are written under the new unique directory. These tests do not establish CUDA/NCCL or FSDP correctness.

After coordinating exclusive availability, the same small real-torchrun contract can be run on exactly two selected GPUs on one node:

```bash
/shared/path/to/pinned/venv/bin/python tests/experimental/signal_trace_contract/run_contract.py \
  --backend nccl --devices 0,1 --out /tmp/flash-signal-trace-nccl-unique
```

The NCCL mode acquires the two cooperative GPU locks non-blockingly, checks GPU memory/utilization and compute applications, and never starts a 16-GPU run. This is a tiny collective contract, not a Megatron FSDP model, checkpoint test or MFU result. The driver retains device locks in the guard and asks the guard to terminate if its parent dies; a separately guarded run is still required for real training. Keep the output and inspect failures rather than retrying blindly. Before production/full-model use, separately verify real Megatron FSDP, node-to-node behavior, process-group stop signals, namespace visibility, timeout and observer teardown, PID reuse, output safety, and overhead under the target training system. The trainer bundle must explicitly include and hash this guard, proxy source and node-built proxy binary; existing pinned OMP manifests must not be silently overwritten.
