# Native 4K QSA shortcut: first-step failure comparison

2026-12-30, `native4k-shortcut-82d4` on 16 H100s failed before completing
optimizer update 1. Master rank 1 first reported a `DistBackendError` at
`finalize_model_grads` → `torch.distributed.all_reduce(num_tokens)`, with
NCCL's `ncclUnhandledCudaError` and CUDA error 2 (out of memory). This is the
observed reporting point; the failing allocation, any earlier asynchronous
error, and its owner are not established. Worker later logged TCPStore failures
after master failed. Both launchers exited 1. No shortcut MFU is available.

The comparison is the earlier native-4K GA1/GBS16/MBS1/EP8/EDP2 BF16 CE64 run
`native4k-ce64-f683`. It completed all 60 updates and its timing window, but
both launchers subsequently exited 143 during observer cleanup. The shortcut
candidate enabled `qsa_packed_shortcut`, added strict WORLD data eligibility
validation and associated source/gate changes; it is not a one-line runtime
change. Both runs recorded chunk=64, the same parallel geometry and the same
rank-0 model-build/before-first-step PyTorch allocation and reservation:
46,159.31 / 46,468 MB as reported by the training log. Rank 0–7 trainable/frozen parameter
and FSDP shard geometry audit fields agree.

Fresh data preflight archives show all 16 ranks' first four 4K updates are
identical between the runs, including per-sample input, label, mask and image
hashes and objective counts. The failed training run wrote no committed rank
traces, so preflight equality must not be described as independent proof of
its actual first batch. No failed-run router histogram, per-rank phase trace,
CPU optimizer event or per-rank VmPin sample was recorded. In the baseline,
rank-0 CPU optimizer initialization began approximately 74.6 seconds after
first-step start; the candidate error was reported approximately 57.6 seconds
after its first-step start. The candidate had not recorded an optimizer event.

NVML `memory.used` is total device memory at about two-second intervals, not
PyTorch live allocations, a device memory breakdown, or an instantaneous peak.
The following are sample maxima over the complete baseline first step
(120.9 s) and over the candidate start-to-error interval (about 57.6 s):

| Node / local GPU | Baseline sampled maximum | Shortcut sampled maximum | Shortcut remaining at sample |
| --- | ---: | ---: | ---: |
| Master GPU1 | 77,437 MiB | 81,005 MiB | 554 MiB of 81,559 |
| Worker GPU1 | 77,277 MiB | 80,981 MiB | 578 MiB of 81,559 |

On each node GPU1 rose from about 75,700 MiB to about 81,000 MiB across one sample
interval, while the other seven GPUs were roughly 71,000–73,000 MiB at the late
candidate snapshot. Both nodes show this local-index pattern; it does not
establish expert load, communicator allocation, fragmentation, or a specific
kernel as the cause. The two nodes' wall clocks were not independently
calibrated. The baseline and shortcut progressed at different rates, so samples
at the same elapsed second need not represent the same model phase.

For the first 58 seconds, both nodes' cgroup memory `oom` and `oom_kill` were
zero and memory-pressure `full.avg10` peaked at zero. Max `memory.current` was
about 950/954 GiB baseline versus 969/970 GiB shortcut, including cache; peak
anon+shmem+unreclaimable-slab was about 92–94 GiB for both. These values do
not measure CUDA pinned host allocations. Both logs warned that
`empty_host_cache` was unavailable. The baseline recorded rank-local `/proc`
VmPin around 543,356 kB on master at its later CPU optimizer initialization;
there is no matching candidate record and `/proc` VmPin is not a complete CUDA
pinned-host allocation accounting.

`audit_4k_shortcut_oom.py` reproduces the NVML/host/preflight comparison and
hashes its inputs. The generated summary is
`/tmp/flash-shortcut-oom-comparison-1230.json`. Baseline node-local snapshots
are `/tmp/flash-native4k-ce64-f683-final/node{0,1}/`; the failed master archive
is `/tmp/flash-native4k-shortcut-82d4-final/node0/` and the independent worker
log snapshot is `/tmp/flash-shortcut-oom-worker-live-1230/`. The latter was
copied from the worker's node-local control files after failure; retain the
independent final worker archive when available. Logs use Asia/Shanghai time.

A meaningful follow-up is an isolated, default-off first-step diagnostic that
records all 16 ranks' allocated/reserved/driver-free memory and phase boundaries
at matching forward, backward and pre-finalize points, together with the exact
packed inputs and local expert load. Any deliberate CUDA synchronization can
change timing and must be measured against the same baseline. Do not alter the
active job or weaken the GPU/memory monitors, and do not present a retry,
allocation-object attribution, or throughput gain as established by these
samples.
