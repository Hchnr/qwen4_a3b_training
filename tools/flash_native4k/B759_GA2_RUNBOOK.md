# b759-derived native 4K GA2 diagnostic

Status: CPU/mock gate and launcher tests only. No real Action58 GA2 audit,
GA2 GPU numerical comparison, memory fit or MFU has been measured. Run only
after the current GPU and shared-I/O work finishes and a fresh, exclusive
16-GPU reservation is obtained. This branch's `src/qwen_sft` and configs were
reconstructed byte-for-byte from the archived b759 source; verify their hashes
again when building a fresh bundle. The launcher and preflight are adapted for
GA2 and require independent review and fresh evidence before any actual run.

The whitelisted workloads are explicitly selected 12-step or 60-step,
node-local, fresh/no-checkpoint
native Action58, BF16, 4K padding/packing, MBS1/GBS32/GA2, EP8/EDP2, Top-10,
CPU AdamW, CE64 and full main/MTP head recompute. It installs the b759 cache
reclaim at the pinned token all-reduce boundary after FSDP finish and records
teardown evidence. The 12-step mode uses zero-based host probe window 9–11;
the 60-step mode sets the host probe window to zero-based 60, outside the run,
so it does not capture host stages in the measured window. The boundary still
synchronizes and calls `empty_cache` each update, and runtime audit sampling
remains enabled; measured throughput includes those costs. The driver does not enable FP8,
change router selection or allow truncation. The existing 2K GA audit is not
used for the new 4K gate. This 12-step diagnostic is an initial OOM and
stability check, not a final MFU measurement. The 60-step mode provides a
provisional coordinated 10–59 timing window, subject to further audit.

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
   `FLASH_PERF_LAST=11` for 12 steps, or both values `60` for 60 steps;
   set `FLASH_PERF_NVTX=0`, `FLASH_PERF_TEARDOWN=1`,
   `FLASH_ALLOCATOR_BOUNDARY_MODE=reclaim`, `QWEN_FLASH_HEAD_RECOMPUTE=1`,
   `QWEN_FLASH_CE_CHUNK_TOKENS=64`, `QWEN_FLASH_MFU_INTERVAL=1`. For 12 steps
   unset `QWEN_FLASH_MFU_WINDOW` and `QWEN_FLASH_MFU_SESSION`; for 60 set them
   to `10:59` and the same unique run session, respectively. Unset allocator
   overrides, `QWEN_FLASH_QSA_DENSE_IMPLICIT` and `FLA_TILELANG`.
4. Run `run/tools/flash_next_headce_preflight.py` once per node with identical
   run/checkpoint/proof, bundle source SHA, audit source SHA, the GA1 node0/1
   manifest SHAs as `--reference-node*-sha256`, the GA2 node0/1 SHAs as
   `--candidate-node*-sha256`, the same unique `--session`, explicit
   `--steps 12` or `--steps 60`, `--audit-not-before-utc` set to the recorded
   session creation time, and the pinned training Python. Set
   `QWEN_FLASH_AUDIT_SESSION` to the run session and
   `QWEN_FLASH_AUDIT_NOT_BEFORE_UTC` to that creation time; both must match
   the freshly collected source-bound audit records. Each output must be a
   new node-local file. This runs the selected no-save proof/recipe check,
   validates the exact GA2 data gate and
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
   `QWEN_FLASH_GA2_SOURCE_SHA256`, `QWEN_FLASH_AUDIT_SESSION`,
   `QWEN_FLASH_AUDIT_NOT_BEFORE_UTC`, `QWEN_FLASH_GA2_GA1_NODE{0,1}_SHA256`,
   `QWEN_FLASH_GA2_GA2_NODE{0,1}_SHA256`, `QWEN_FLASH_B759_PREFLIGHT{0,1}`
   and `QWEN_FLASH_B759_PREFLIGHT{0,1}_SHA256` to the independently verified
   values. Start both nodes together using `run/start-node.sh RUN NODE PORT
   INIT PROOF TOKEN_FILE STEPS`, where STEPS is explicitly `12` or `60`. It
   runs the launcher under the source-bound local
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
the separately selected 60-step mode be considered. It requires a new bundle,
new session and audit creation time, a fresh GA1/GA2 60-update data audit,
fresh two-node preflights, authentication, no-save proof, resource admissions
and locks. The selected horizon and `10:59` window are included in the
authenticated identity; a 12-step preflight cannot authorize a 60-step run.
The caller must create a genuinely unique session and truthful UTC creation
time: the local gate cannot independently establish global uniqueness.
`flash_next_ga2_acceptance.py` checks clean exits, the provisional
candidate, all 16 complete GA2 traces and all 800 per-rank runtime records in
the window. A PASS covers only those checks; it does not compute MFU or
authenticate the estimator and model. Bind the source/model and run the
unchanged estimator separately on the same raw window; report effective
token/s and conditional, assumption-based MFU with its limits.

The required 4K GA1/GA2 audit checks all 120 GA2 packs per rank and compares
the first 60 packs per rank to 4K GA1. It does not prove equivalence with the
2K GA4 data stream or validate the unshared suffix against that stream.
`compare_2k_ga2_admission.py` is a separate optional common-sample-prefix
check; even a PASS establishes only its reported prefix scope, not equality
of the full datasets, batching trajectory, gradients, or training outcome.
