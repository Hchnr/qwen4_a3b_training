# Torchrun signal observer contract

The optional Linux tracer follows only the torchrun leader thread. Signals delivered to other threads may not be observed; the observer is not a complete record of signal provenance and its synchronous event logging can perturb performance. It records original `siginfo` fields without changing the forwarded signal.

For SIGTERM with a visible positive `si_pid`, the observer immediately takes a best-effort snapshot of that PID's `/proc` stat, short comm, and PID namespace. It reads stat before and after the other fields and reports `ok`, `gone`, `permission`, `changed`, `unknown`, or `not_visible`; namespace lookup has its own status. Even `ok` is not proof that the process was the sender: PID reuse can happen before the first read, and namespace visibility can hide or translate a PID. The event explicitly sets `sender_proc_identity_proven` to false. No process command line, environment, or credentials are collected.

CPU unit tests exercise a live long-lived sender and a fast-exiting sender, simulated PID reuse and disappearance, simulated distinct PID namespaces, and signal forwarding. The namespace case is a procfs fixture, not a cross-namespace kernel integration test. The Gloo contract runs a real two-rank torchrun; neither test measures model training or MFU.
