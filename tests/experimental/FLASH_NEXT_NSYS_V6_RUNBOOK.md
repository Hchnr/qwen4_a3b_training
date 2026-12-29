# Single-rank 2K GA4 optimizer/NCCL Nsight diagnostic — prepared, not run

Scope: a **separate**, fresh 16-GPU BF16 2K GA4 no-save diagnosis, after the
current training, the already queued 4K test, and the router A/B release the
nodes. Do not attach to an existing rank or add a profiler to the 4K/router
comparison. Rank 15 captures CUDA, NCCL and NVTX; its serial CPU optimizer also
annotates preflights, D2H enqueue/wait, CPU Adam and H2D enqueue/wait. The
60-step learning-rate horizon remains unchanged; this profiler experiment stops
after step 16 and has **no coordinator MFU window**. The existing window requires
at least 50 steps: attempting `10:14` is invalid. Profiler timing and single-rank
results are not MFU or the full WORLD critical path.

Baseline is strict-router v6 manifest
`d89bd61f15be95980242954f37078256ecc71d482e650c5a3694e637ddbf20a3`.
The assembled profiler manifest is
`9b87335940465c17ffd62cbde943fc620d2ef3e8d4f1bc8bf863bc4c56be2896`.
Only `rank_gate.py`, `launcher.py`, `proof-check.py`, and the serial
`bucketed_cpu_adamw.py` differ from that baseline; six profiler/NVTX files are
added. No overlap optimizer is introduced. The rank receives the guard's `GO`
and keeps its PID, then only the selected rank execs the Nsight wrapper. The
already-consumed guard token is removed from the profiled child's environment;
Nsight capture also sets `--discard-environment=true`. No guard or resource
supervision is disabled in the 16-rank launcher.

## Required safety gate

CPU tests: 34 passed for serial NVTX, bounded optimizer, safe post-GO exec,
Nsight capture and summaries, plus snapshot assembly; prior single-GPU Nsight
smoke captured CUDA kernels/memcpy and propagated exit 17 / TERM, **without
NCCL/FSDP/torchrun**. A controller-only two-rank test of actual v6
`runtime_guard.py` and patched rank gate with fake torchrun/Nsight verified
normal/failure exit, original rank PID, auth-token removal and descendant
reaping (`/tmp/flash-nsys-guard-cpu-1230-v2/summary.json`). This is not the
real torchrun process tree. The added `nccl` trace option is supported by Nsight
2026.2.1 on both nodes but has not been exercised with actual NCCL.

**Before any 16-rank profile, pass the real two-GPU tiny normal + TERM test.**
The driver uses actual torchrun, NCCL, Megatron FSDP v2, the production
finite/norm/clip wrapper, serial optimizer and CUDA/NCCL/NVTX tracing. It checks
GPU0/1 idle, requires 32 GiB measured cgroup headroom, takes the two existing
node-local GPU locks, validates the source manifest, monitors cgroup memory/OOM, captures rank 1, compares
three updates' BF16 weights/FP32 optimizer states, then sends TERM to the test's
own guard and requires `INCOMPLETE` and an empty reaped tree. It waits to release
locks until both GPUs are verified idle. Its `supervisor.ready` is a tiny-test
handshake, **not** the production external supervisor; a full process-tree and
production-supervisor integration check remains required before 16 ranks. The
test uses random tiny data and has no checkpoint or MFU claim. Keep all raw logs
and `summary.json`; a failure means no big-model profile.

## Reproducible assembly and tiny test

On the controller, in the branch checkout:

```sh
python3 tools/flash_next_prepare_nsys_v6.py \
  /tmp/flash-router-ga4-v6-strict-e97a634 \
  /tmp/flash-nsys-ga4-v6-serial-prep-1230-v5
sha256sum /tmp/flash-nsys-ga4-v6-serial-prep-1230-v5/source.sha256
```

The destination must not already exist; the copy already assembled locally
can be used as-is after `sha256sum -c source.sha256`. To put the same manifest
on both nodes, archive exactly that directory, copy it to each node, and unpack
into a **new** `/tmp/flash-nsys-ga4-v6-serial-prep-1230-v5` with mode 0700.
Do not include tokens, proof outputs, old `__pycache__` or runtime artifacts in
the archive: select only entries listed in `source.sha256` plus the manifest.
Recheck `sha256sum -c` and its pinned digest independently on both nodes.
Copy these two branch files to the same paths under a new local directory on
the chosen worker:

```text
tests/experimental/flash_next_nsys_guard_tiny_driver.py
tests/experimental/flash_next_nsys_fsdp_tiny.py
```

With no competing job and the worker's `/tmp/qwen4-kickoff-megatron`/venv
restored, execute on that worker:

```sh
/usr/bin/python3 /tmp/flash-nsys-tiny-src/tests/experimental/flash_next_nsys_guard_tiny_driver.py \
  --source /tmp/flash-nsys-ga4-v6-serial-prep-1230-v5 \
  --output /tmp/flash-nsys-tiny-check-1230
```

Use a new output name on each real attempt; inspect both cases' output and
exit states. Never kill any unknown process or bypass a failed resource check.
If the target cannot be proved idle, do not run. Tiny validation is still
pending at the time of this document.

## Full profile command after the gate

Create a new `/tmp/flash-nsys-ga4-profile-1230` directory on **both** nodes,
mode 0700, for the rank marker and output; the paths and session must be
identical on both nodes. Use a new mode-0600 peer token file in each snapshot,
with identical random 64-hex contents. Transfer the file privately; do not
print its value or place it in a shell command line. Use a fresh unused port
whose range `39537..39542` is free. The existing launcher repeats resource,
source, proof, input and authenticated peer admissions.

On each node, set `node=0` on master, `node=1` on worker and start these
commands under the existing process-owning launcher; the other node must be
started within its admission deadline. Store each launcher's stdout and exit
status separately. Example:

```sh
run=/tmp/flash-nsys-ga4-v6-serial-prep-1230-v5
initial=/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training/outputs/flash-next.bbCEKuZ4/runs/flash-next-180b-unverified.8Xvj5GX3
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
export QWEN_FLASH_NSYS=1 QWEN_FLASH_NSYS_RANK=15
export QWEN_FLASH_NSYS_SESSION=flash_ga4_opt_1230
export QWEN_FLASH_NSYS_MARKER=/tmp/flash-nsys-ga4-profile-1230/target.json
export QWEN_FLASH_ADAMW_NVTX=1 QWEN_FLASH_ADAMW_NVTX_RANK=15
/usr/bin/python3 "$run/launcher.py" \
  --run "$run" \
  --audit /tmp/flash-integrated-ga4-qsa-v6/ga-audit \
  --baseline /tmp/flash-integrated-ga4-qsa-v6/baseline-audit \
  --init "$initial/checkpoint" --proof "$initial/verified-import-proof.json" \
  --python "$python" --hf-source /share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4 \
  --session ga4-nsys-v1 --source-sha256 9b87335940465c17ffd62cbde943fc620d2ef3e8d4f1bc8bf863bc4c56be2896 \
  --ga-source-sha256 685a8c16a2dc0ee4f5e23420dcce72477a09b69c4d3402942cc410890d391eb2 \
  --ga-node0-sha256 50698765c25be89e0dc239606efa408c8a924c40b072413bf61ec25deea38c75 \
  --ga-node1-sha256 c95581be049af76c1b614caa4c87236420209d19066b9281130629a4f252ad35 \
  --baseline-sha256 bbdf76cd5fb89602ed2ac0d7c355d41c4fc64765a890ec0c8d9258787c72ca88 \
  --proof-sha256 ebe3a413a2a9410cd8caa89b7f97622c8f6bab86f75625f09622743eef5fee0b \
  --token-file "$run/diagnostic-peer-token" \
  --master-host job-7c3019b9-453e-4d8b-8cf6-21aa25efb70a-master-0 \
  --node "$node" --ga 4 --qsa-mode 1 --rendezvous-port 39537
```

On the worker, wait until `target.json` exists and the launcher's
`diagnostic-node1/local-control-path` identifies its own actual log. Before step
10 completes, start the controller with these exact paths:

```sh
control=$(cat "$run/diagnostic-node1/local-control-path")
"$python" "$run/flash_next_nsys_capture.py" \
  --target-rank 15 --session flash_ga4_opt_1230 \
  --marker /tmp/flash-nsys-ga4-profile-1230/target.json \
  --log "$control/train.log" \
  --output /tmp/flash-nsys-ga4-profile-1230/rank15 \
  --record /tmp/flash-nsys-ga4-profile-1230/capture.jsonl \
  --after-step 10 --through-step 12 --wait-timeout 1800 --capture-timeout 300
/usr/local/cuda/bin/nsys export --type=sqlite \
  --output=/tmp/flash-nsys-ga4-profile-1230/rank15.sqlite \
  /tmp/flash-nsys-ga4-profile-1230/rank15.nsys-rep
"$python" "$run/flash_next_nsys_sqlite_summary.py" /tmp/flash-nsys-ga4-profile-1230/rank15.sqlite
"$python" "$run/flash_next_nsys_optimizer_summary.py" /tmp/flash-nsys-ga4-profile-1230/rank15.sqlite
```

The controller rejects missed boundaries and checks rank PID/starttime/session.
Each output path must be new. The SQLite summary reports host NVTX spans and
only uniquely correlated runtime/memcpy events; unlinked/ambiguous copies are
explicitly counted. CUDA memcpy kind IDs remain raw; GPU memcpy may be
accompanied by conversion kernels, and wait spans include queued work. Kernel
name matches and per-rank simultaneous activity do not prove hidden
communication latency. Record actual observed boundaries, complete two-node
exit/guard results, resource pressure and profiler overhead. If either node,
the monitor, the controller or the capture fails, retain evidence and classify
the run incomplete; do not restart or attach to an old process automatically.
