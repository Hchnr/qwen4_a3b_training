# b759-derived native 4K GA2 diagnostic

Status: CPU/mock gate and launcher tests only. No real Action58 GA2 audit,
GA2 GPU numerical comparison, memory fit or MFU has been measured. Run only
after the current GPU and shared-I/O work finishes and a fresh, exclusive
16-GPU reservation is obtained. This branch's `src/qwen_sft` and configs were
reconstructed byte-for-byte from the archived b759 source; verify their hashes
again when building a fresh bundle. The launcher and preflight are adapted for
GA2 and require independent review and fresh evidence before any actual run.

The only whitelisted workload is 12-step, node-local, fresh/no-checkpoint
native Action58, BF16, 4K padding/packing, MBS1/GBS32/GA2, EP8/EDP2, Top-10,
CPU AdamW, CE64 and full main/MTP head recompute. It installs the b759 cache
reclaim at the pinned token all-reduce boundary after FSDP finish, with host
probe window 9–11 and teardown evidence. The driver does not enable FP8,
change router selection or allow truncation. The existing 2K GA audit is not
used for the new 4K gate. This 12-step diagnostic is an initial OOM and
stability check, not a final MFU measurement.

1. After both nodes are free, create fresh node-local bundles from this exact
   checkout using `prepare_bundle.py --repo REPO --template TEMPLATE --output
   /tmp/UNIQUE`. The template must contain the already-reviewed peer watcher,
   progress watcher, `ga_admission.py` and monitor scripts; no old admissions,
   authentication token, logs, or training outputs are reused. Preserve and
   independently compare both bundle source-manifest SHAs and the audit source
   manifest SHA. The bundle includes `ga2-audit-node.sh`, the source-bound
   GA2 gate, preflight, b759 probe, subreaper and teardown scripts.
2. As documented in `GA2_AUDIT.md`, run the real CPU/Gloo GA1 then GA2 audit
   concurrently on both nodes, each phase with a new port. Bind 60 updates on
   all 16 ranks and collect all four node manifests and exits on both nodes.
   Run `ga2_admission.py` with the four manifest SHAs and audit-source SHA. It
   compares every rank's first 60 GA1/GA2 packs and checks all 1,920 GA2 packs,
   labels, masks, images, geometry, padding, boundaries and 15 global
   denominators. A data-gate PASS is not training authorization.
3. Create fresh, private (`0700`) empty `perf-output`, `perf-output/allocator`
   and `perf-output/teardown` directories next to `run` on each node. Set
   `FLASH_PERF_OUTPUT`, `FLASH_ALLOCATOR_OUTPUT`, `FLASH_PERF_FIRST=9`,
   `FLASH_PERF_LAST=11`, `FLASH_PERF_NVTX=0`, `FLASH_PERF_TEARDOWN=1`,
   `FLASH_ALLOCATOR_BOUNDARY_MODE=reclaim`, `QWEN_FLASH_HEAD_RECOMPUTE=1`,
   `QWEN_FLASH_CE_CHUNK_TOKENS=64`, `QWEN_FLASH_MFU_INTERVAL=1`; unset
   `QWEN_FLASH_MFU_WINDOW`, `QWEN_FLASH_MFU_SESSION`, allocator overrides,
   `QWEN_FLASH_QSA_DENSE_IMPLICIT` and `FLA_TILELANG`.
4. Run `run/tools/flash_next_headce_preflight.py` once per node with identical
   run/checkpoint/proof, bundle source SHA, audit source SHA, the GA1 node0/1
   manifest SHAs as `--reference-node*-sha256`, the GA2 node0/1 SHAs as
   `--candidate-node*-sha256`, the same unique `--session`, and the pinned
   training Python. Each output must be a new node-local file. This runs the
   12-step no-save proof/recipe check, validates the exact GA2 data gate and
   samples GPU/host/cgroup resources. Copy both preflight JSON files to both
   nodes, independently verify their SHA and ensure their identities match.
   Within 15 minutes of those checks, obtain and verify exclusive node/GPU
   locks, create a fresh private peer token, and run the bundled
   `run/tools/flash_next_preflight_admission.py` on both nodes concurrently
   with each node's own `--node`, local `--report`, `--directory RUN`, common
   master `--address`/unused `--port` and `--token-file`. It exchanges the
   complete identity and fresh challenges and writes the two admission markers
   on each local node; do not copy old markers. The markers bind canonical JSON
   preflight hashes, whereas the launcher separately verifies the raw-file
   preflight SHA256s. Preflight is not a resource reservation. Keep the b759
   host PSI/cgroup monitor thresholds.
5. Set `QWEN_FLASH_B759_MANIFEST_SHA256`, `QWEN_FLASH_B759_PROOF_SHA256`,
   `QWEN_FLASH_B759_SESSION`, `QWEN_FLASH_GA2_AUDIT_ROOT`,
   `QWEN_FLASH_GA2_SOURCE_SHA256`, `QWEN_FLASH_GA2_GA1_NODE{0,1}_SHA256`,
   `QWEN_FLASH_GA2_GA2_NODE{0,1}_SHA256`, `QWEN_FLASH_B759_PREFLIGHT{0,1}`
   and `QWEN_FLASH_B759_PREFLIGHT{0,1}_SHA256` to the independently verified
   values. Start both nodes together using `run/start-node.sh RUN NODE PORT
   INIT PROOF TOKEN_FILE`. It runs the launcher under the source-bound local
   subreaper. The launcher independently checks both preflight identities,
   source/manifest/proof SHAs, GA2 data evidence and no-save proof before it
   can begin monitoring or training. Preserve each node's outer log, subreaper
   result, launcher exit, local control logs, all rank boundary records and
   training traces. Any missing evidence or nonzero exit is incomplete.

Monitor each rank's allocated/reserved/active/inactive split bytes, CUDA free,
retries and OOM, plus GPU utilization/NVML, loss, norm and skips. The initial
conservative operational threshold is >=2 GiB free per rank after each logged
reclaim, with no OOM or skipped update; it does not guarantee unobserved phases
are safe. Monitor both nodes' memory.current/anon/file/shmem, PSI, OOM events
and all process exits. Do not loosen existing PSI or collision guards if host
pressure returns. The b759 cache action increases synchronization and may
change throughput; use a separately admitted matched observe/reclaim A/B to
measure overhead. A partial trace, 12 steps or a host-aborted run is not a
50-step MFU result.

Only after the 12-step run is successful, stable and numerically vetted should
a separate 60-step configuration be implemented. The existing launcher,
probe, teardown, data/proof and preflight identities are explicitly restricted
to 12; they must not be edited or bypassed in a running bundle. A 60-step run
requires its own source and no-save proof, fresh two-node data/resource/
identity admissions, locks, complete observer/exit tests and a 10–59 window
covering 50 successful updates. Compute effective token/s and conditional MFU
from its actual synchronized raw trace and the unchanged estimator.
