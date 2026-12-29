# Final-latch protocol: two-node WORLD16 CPU fault test

On 2026-12-30, source `hcr/flash-next-final-protocol-1230@d2bb4dc` was
packaged into the same node-local bundle on both nodes; archive SHA256 was
`d0c30ee23387a8cf72c2a95fbc005b7439f0d32ba682de46bc786419c6a394ea`.
The launcher explicitly reserved a coordinated slot with CPU affinity 96–111;
all 16 fake ranks had `CUDA_VISIBLE_DEVICES=''`. Real torchrun, rank guard,
SO_PEERCRED registration, PID/starttime ancestry checks, Gloo WORLD16,
final gate, independent local supervisors, authenticated cross-node peer
exchange and observer cleanup were exercised. The optimizer/update state was a
fixture, and CUDA synchronization was a no-op: this was not real training.

| Scenario | Guard exit node0 / node1 | Supervisor exit node0 / node1 | Marker node0 / node1 | Peer release node0 / node1 |
| --- | --- | --- | --- | --- |
| Successful final update | 0 / 0 | 0 / 0 | yes / yes | yes / yes |
| Skip | 1 / 1 | 0 / 0 | no / no | no / no |
| NaN | 1 / 1 | 0 / 0 | no / no | no / no |
| Pending uncommitted state | 1 / 1 | 0 / 0 | no / no | no / no |
| Rank disappears | 1 / 1 | 0 / 0 | no / no | no / no |
| Invalid final marker | 1 / 1 | 1 / 1 | invalid / invalid | no / no |
| Wrong registered identity | 1 / 1 | 0 / 1 | yes / yes | no / no |
| TERM during startup | 1 / 1 | 0 / 0 | no / no | no / no |

A supervisor exit 0 in a fault case means it observed the tracked guard exit;
the guard's actual nonzero status remains authoritative. A marker alone never
means success. In the success case, the GPU observer was an alive fake process
that stopped writing only after peer release. Both supervisors stayed healthy
for over 4.31 seconds without new GPU samples (stale threshold 1 second) while
memory sampling continued; after the fake ranks exited, the observer-tree
cleanup returned CLEAN on both nodes. This is a stalled-sampler simulation,
not a real Linux D-state or a blocked `nvidia-smi` child.

Every case reported CLEAN observer cleanup on both nodes and zero remaining
registered rank identities. The controllers verified no processes belonging to
the test bundle remained and deleted the per-case private token files. The
CPU slots were returned to the launcher. Direct pidfd/real child-tree tests and
simulated D-state/identity failure tests also passed locally; a real D-state
task cannot be forcibly reaped and must make cleanup INCOMPLETE.

Raw per-node artifacts and controller summaries were copied to
`/tmp/flash-final-protocol-world16-evidence-d2bb4dc/`, with no private token
files in either archive:

```text
0be00a24f86bc242cb1ac7c251101c8ce74622c38a73356cd238c29517c1286f  controller-success.json
ddd115c72683bab9f42c3fa22fc60f0357220fce9cdfecb4cf3a3fd48c07163f  controller-faults.json
d49bc6ae50f26cebbe4757bacb1a6073efe67de396385750c3a4a57d0fc951cf  node0.tar
8ad0be112f11209df8b3348f96eaa6ee60c48fc6af48475c79186ca60c1fa464  node1.tar
```

The node-local copies are under `/tmp/flash-final-protocol-world16-d2bb4dc/`.
These are ephemeral test artifacts. Tests do not prove real GPU/NCCL execution,
real D-state cleanup, 180B model updates, optimizer behavior, or the exact
native-4K production launcher. The just-observed 4K launcher starts direct
`timeout ... torchrun` and does not contain this independent rank guard. An
explicitly reviewed native-4K integration must preserve its existing data,
source and peer admission gates; this result does not authorize replacing the
4K wrapper or disabling strict monitors.
