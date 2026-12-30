# Signal provenance prototype for diagnostic torchrun

This is a standalone, CPU-only feasibility probe; it does not instrument or launch training. The c11 torchrun processes received SIGTERM, but the saved supervisor and launcher logs do not identify its sender. Their source remains unknown.

Build and run only against the process created by the probe:

```bash
cc -std=c11 -Wall -Wextra -Werror -O2 tools/flash_next_signal_ptrace_probe.c -o /tmp/flash-signal-probe
/tmp/flash-signal-probe
/tmp/flash-signal-probe --sigint
/tmp/flash-signal-probe --parent-sender
/tmp/flash-signal-probe --inject-bad-expectation  # expected exit 1; signal still forwarded
python -m unittest discover -s tests/unit -p test_flash_next_signal_ptrace_probe.py -v
```

The probe uses `PTRACE_TRACEME` on its own child. At a signal-delivery stop it checks `PTRACE_GETSIGINFO` against the known sender, forwards the same signal using `PTRACE_CONT`, and verifies normal signal termination. It exits nonzero for failed provenance, forwarding, or setup; exit 77 explicitly means ptrace is unavailable. The test also exercises an intentionally wrong sender expectation and requires fail-closed status without swallowing the signal. No GPU or existing process is touched.

On the investigated containers, the minimal probe successfully matched `si_pid` and `si_uid` on both nodes, but `strace`, readable signal tracepoints, CAP_SYS_ADMIN, CAP_SYS_PTRACE, CAP_BPF and CAP_PERFMON were unavailable. This does not establish that ptrace integration with PyTorch, NCCL, or distributed training works. A sender outside the tracee's PID namespace can appear as PID 0; a sender can exit before its identity is resolved. Kernel-generated signals and codes require separate handling. Never infer a sender from timing or claim identification when fields are unavailable.

A future opt-in experiment could place a narrowly scoped tracer between the existing runtime guard and torchrun. The tracer would follow only torchrun's signal delivery (not syscall events or rank children), write signal number, `si_code`, PID/UID, target PID/starttime, and monotonic and wall timestamps to a protected node-local file, then preserve the original signal. A secure pipe or equivalent authenticated channel would report the actual torchrun PID and starttime to the guard. The guard's existing rank PPID/identity checks, pidfd targets, supervisor, timeout handling, process-group termination, and child-draining rules must be adapted to the extra parent without weakening them. Tracer startup failure, missing or malformed identity, incomplete logs, unforwardable signals, or unreaped descendants must fail closed; the observer must not silently disable itself or swallow a signal.

Before any full-model use, test normal exit and signal forwarding, target death, invalid identity, process groups, peer/node failure, SIGKILL, simultaneous signal and exit, shutdown races, cleanup and PID reuse using CPU tests, then run a bounded two-GPU FSDP contract including no-save teardown. Measure overhead and numerical behavior against an untraced run; test both nodes and record permission failures. This proposal is diagnostic only and must not delay normal MFU measurements indefinitely.
