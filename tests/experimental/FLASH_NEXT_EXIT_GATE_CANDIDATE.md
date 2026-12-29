# Experimental, default-off final-latch and supervisor candidate

This branch is not installed into a real launcher. The source snapshot is based
on the GA4 QSA v6 diagnostic; current native-4K launchers have independent data
admission, identity and cleanup changes and must never be replaced wholesale
with this older launcher. No shared worktree, running process, or GPU was changed.

The optional path records a final Action callback result only after the update,
CPU optimizer audit, loader commit, output writes and optional telemetry succeed.
A callback placed after the existing Action and MFU end callbacks checks the
requested final iteration, skipped flag, finite loss and grad norm, committed
loader, empty staged buffer, the single unpoisoned and globally committed CPU
optimizer, and a successful CUDA synchronization. It arms guards against
subsequent normal model forward, wrapper/owner optimizer step, loader commit,
buffer start and public autograd backward/grad. Every rank must report through
the live WORLD collective before either local-rank-0 publishes an exclusive
`ALL_RANKS_FINAL_LATCHED` marker. Ranks remain alive and latched waiting for
the peer release; a deadline or any local failure raises an error.

Experimental `runtime_guard.py` independently registers each rank's PID and
Linux starttime after SO_PEERCRED and direct agent-parent validation. The
supervisor's separate thread checks the local registry and each currently live
rank against the marker, exchanges the common marker digest with the peer via
the existing authenticated admission protocol, checks local identities and
marker again, then publishes a matching release. The supervisor main thread
continues to monitor memory, aborts, guard/observer identities and file growth
throughout the exchange. Once the identical marker and authenticated peer
proof are accepted, a nonextendable 90-second shutdown window may tolerate
only stale GPU/progress sample files. Memory observer failure/staleness,
local abort, watcher or target identity loss, marker mutation, bad peer evidence,
and all other failures retain the original termination path. Actual launcher
and child exit codes and descendant cleanup remain required for success; the
marker is never itself a successful exit or checkpoint.

After the rank guard proves its tree empty, the opt-in launcher uses
`observer_cleanup.py` to freeze the two identified GPU/progress observer trees,
enumerate their children and send TERM through pidfds bound to PID/starttime.
An unknown identity, a surviving D-state task or any unreaped descendant
produces `INCOMPLETE` and a nonzero launcher exit. It does not pretend a D-state
kernel task can be forcibly reaped. Training-period monitoring is unchanged.

The path is activated only by the isolated experimental launcher's explicit
`QWEN_FLASH_FINAL_GATE_ENABLE=1` with the run's unique private token and source
manifest; defaults retain the original strict supervisor. The callback's
`QWEN_FLASH_FINAL_GATE_RUN_ID` is derived internally from that run identity and
is only accepted for a local, fresh, no-save diagnostic with an MFU window.
Never print or copy the private token into a report. This mechanism assumes
same-user training and guard processes are trusted; a same-UID attacker with
write access to local evidence is out of scope. It is not a general production
checkpoint, restart, or security-attestation protocol.

Validation completed on CPU only:

- `test_final_world_gloo.py`: real WORLD2 Gloo, success, rank exit, skip, NaN,
  and uncommitted pending state. Failures published no marker.
- `test_final_callback_order.py`: pinned Megatron `CallbackManager`, default
  path unchanged, final hook at the end and run identity validated.
- `test_final_supervisor_cpu.py` and `test_flash_next_exit_gate.py`: real
  `/proc` ancestry/starttime and pidfd TERM on owned subprocesses, no residual
  test children, a live non-writing process simulating an observer's D-state,
  unchanged strict training-period behavior, marker/rank identity failures,
  authenticated peer success and mismatch, marker-bound release, finite
  deadline, memory abort, CUDA synchronization failure and local invalid state.
  Observer cleanup was tested with real owned subprocess trees and a simulated
  D-state. These tests use fake training and do not reproduce an actual D-state kernel.

The two-node WORLD16 fake-rank driver (`final_protocol_controller.py`,
`final_protocol_node.py`, `final_protocol_fake_rank.py`) ran in a coordinated
CPU-only slot. It exercised the real experimental rank guard, supervisor,
authenticated peer, latch, and cleanup with all GPUs hidden. Success and seven
fault cases passed on both nodes; see `FINAL_WORLD16_CPU_20261230.md` for
actual exit codes, cleanup evidence, source hash and limitations. The driver
isolates per-case paths and CPU affinity and transfers per-case peer secrets
over SSH stdin without printing them. None of this proves real GPU, NCCL, FSDP,
optimizer updates, full callback teardown, actual D-state reaping, or production
launcher correctness. A real GPU run requires separate source/manifest
integration, explicit resource admission and review. Existing strict
monitoring continues until then.

## Native 4K source overlay

This branch is based on actual chunk64 4K code `ce02716`; its source-only
commit `d2746ed` adds the optional final callback while preserving the 4K chunk
setting and existing data/configuration. The just-completed native-4K runtime
snapshot uses direct `timeout ... torchrun`, not the independent v6 rank guard.
Therefore this branch deliberately does not replace its launcher and cannot run
the final protocol yet: it still needs an audited 4K-specific guard/launcher
integration that retains its existing fresh native-4K data gate, peer
monitoring, identity checks, and no-checkpoint protections. The separately
recorded two-node WORLD16 test used the v6 guard's mode 0; this branch's added
native4k-ce64 mode and rank barrier were not exercised by that test. Local CPU
unit/contract checks and five WORLD2 Gloo scenarios passed against this source;
none validates the unintegrated 4K launcher or a GPU run.
