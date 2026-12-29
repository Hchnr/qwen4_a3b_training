# Final supervision: WORLD16 exit-race test

CPU/Gloo fixture only; no GPU, NCCL, real model, or end-to-end training launcher. Source `59fed7a`; archive SHA-256 `206a87f78614c25cef27d4c14ea458d25ef2fe777a4f596b277967d594498780`. Eight fake ranks per node, two nodes, CPU 96–111, CUDA hidden. The fixture invokes the real rank guard, peer verifier, supervisor and final latch. The prior review's local real-process regression also separately exercises the launcher's supervisor status propagation.

Normal case: both guard and supervisor return 0, peer release is authenticated. For each injected case on node 1 the fixture waits for peer release, pauses only its own supervisor, waits until the guard and all ranks exit 0, injects a fault, then resumes supervision. Node 1 returns guard 0 / supervisor 1 in each case:

| Injected fault | Supervisor reason |
| --- | --- |
| `memory.abort.json` created | memory guard reported local abort |
| GPU observer process exited | gpu exited or identity changed |
| terminal marker replaced | end-stage marker unavailable during grace |

In the three cases node 0 completed normally. All case fixtures returned PASS, 16-rank registrations had no survivors, observer cleanup reported CLEAN (the deliberately killed observer had already been reaped), private peer tokens were removed, and no test process remained on either node. The guard test does not claim a complete native4K launcher or hardware validation; default-off policy remains.

Control evidence `/tmp/flash-final-race-59fed7a-evidence/` SHA-256:

- `results.json`: `e85b3f982078fade6094f74980d1224cfb52098da5fa4a64560f06113141fabe`
- `node0.tar`: `491f9450e5f2db943882098e934b30739e8df8cc3fe112d0a6430a3b41a4a566`
- `node1.tar`: `49e4094857b871f422b3316357ea854f59044b59ab6108fb167c10f35d9891ed`
