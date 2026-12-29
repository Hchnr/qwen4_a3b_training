# Peer identity and two-node fault test

The diagnostic launcher already checked peer-watch liveness; the GA4 overlap logs confirm that check did run after the peer timed out. This candidate strengthens the existing check by binding the peer PID to its `/proc` start ticks and treating zombie/exited/reused identities as dead, including during initial authentication. It does not identify why the GPU observer stopped and does not imply that the master exit 137 was fully diagnosed.

On both actual nodes the CPU unit suite passed five checks: live/exited peer, synthetic start-tick mismatch, a real zombie for which `kill -0` succeeds, a command name containing spaces, and the diagnostic-loop ordering plus exact helper reuse in this harness. For the two-node fault experiment, the existing authenticated TCP `peer_watch.py` ran on both nodes on a dedicated test port; the harness reproduced the launcher's peer identity check around test-owned `sleep` targets. Once both peers authenticated, the test sent TERM by pidfd only to its verified worker-side peer. Both harnesses detected local or remote peer loss and terminated their own test target, with target rc=143; both test targets exited. `results/` preserves the node logs; the test token was not retained there.

The current launcher contract suite plus peer identity suite passed 32 tests on each node; the two `launcher-unit-node*.txt` files include the source hashes.

This is a TCP and shell-control fault harness, not the full production launcher or a GPU/model training test. It neither relaxes independent memory/GPU guards nor demonstrates normal teardown under a stalled GPU observer.
