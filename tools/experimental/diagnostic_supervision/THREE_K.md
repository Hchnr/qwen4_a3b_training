# 3K standalone research adapter

Status: **partial integration, not an admitted launcher**. Do not start a run
from these files alone. `flash_next_stage4_three_k_train_node.sh` preserves the
existing node guard, peer and resource observers, but it requires an immutable
node-local bundle and a pinned runtime smoke before execution. The existing
GA4 resource/proof preflight and GA4 data audit are not 3K admission.

The bundle must contain the existing watchdog, its node-local monitors, peer
watch, reaper, rank gate and finish/collection utilities. Bind every file in its
`source.sha256` manifest, including all Python files under `src/qwen_sft/` and
`tools/` and the 3K config. The guarded command now targets
`tools.flash_next_stage4_three_k_rank`. The 3K provider performs fresh private
data capture, identity agreement and QSA admission after verified import and
before the first batch. `three_k_launcher.py` invokes `three_k_preflight.py`
twice, performs authenticated two-node exchanges, and invokes the outer reaper;
the historical 2K audit there checks source provenance only. Its adapter has
passed a mocked CPU contract but not a real two-node runtime smoke. The node
script's legacy marker existence checks by themselves are not authentication.
The launcher holds both existing cooperative GPU lock families through
outer-reaper cleanup. These process-held locks do not survive a forced SIGKILL
of the launcher; the independent GPU inventory check remains necessary.

The 3K proof checker `tools.flash_next_stage4_three_k_proof_check` uses the
original import proof and verifies the no-save BF16 recipe; its real proof and
two-node preflight still require a pinned runtime smoke. Copy the dedicated node
script, launcher, and preflight to their expected root names in the immutable
bundle, replacing the GA4 versions. `tools.flash_next_stage4_three_k_bundle`
builds it from a pinned base manifest, the immutable 3K Git revision, and the
pinned watchdog Git revision; it creates no credentials or admission markers.
The builder has CPU contracts, but the actual node-local deployment, pinned
runtime preflight and post-run collector still require validation. Pairing
receipts are intentionally absent for this standalone B arm.

Run contract: `QWEN_THREE_K_VARIANT=B`,
`QWEN_THREE_K_COMPARISON=single_arm`, `QWEN_THREE_K_STEPS=60`, an identical
fresh 64-hex `QWEN_THREE_K_NONCE`, explicit
`QWEN_FLASH_QSA_DENSE_IMPLICIT=0` or `1`,
`QWEN_FLASH_QSA_PRECAST_TEACHER=0`, and `QWEN_FLASH_MFU_INTERVAL=1`.
The launcher requires `--omp-threads 2` or `8`; the node script sets
`OMP_NUM_THREADS`, and every rank checks its actual PyTorch thread count. The
2K-only `QWEN_FLASH_DIAGNOSTIC_OMP_THREADS` variable must be absent.
Do not set the legacy MFU window/session or a paired receipt descriptor. The
same verified logical first update is repeated for this diagnostic, not 60
different batches. Measure actual effective tokens and full step wall time,
including data checks and added synchronization; incomplete QSA/backend or
trace evidence means MFU remains incomplete. This adapter has not passed a
real WORLD16 3K training run or established a throughput result.
Node-local trace records include per-document lengths and image-grid geometry
needed by the MFU tool; they contain no source IDs, text, labels or pixel data.
Keep the node output private and report only aggregated results.

Optional `--ga 4` changes the 3K standalone arm to GBS64. For this bounded
experiment each rank re-fetches and verifies its original two 3K packs in the
order 0, 1, 0, 1 on every update. Thus the optimizer sees duplicated samples,
not 64 unique packs; this changes the global batch and update schedule. CE,
MTP and all QSA counts include every occurrence, and the usual global token
normalization remains in effect. This arm is single-arm only and must not be
represented as a paired A-prime comparison. `--ga 2` remains the default.
The collector must be run with the matching `--ga 4`, using this arm's own
rank traces, runtime audits, routers and wall clocks. No GA4 GPU result is
implied by the adapter or by the earlier GA2 60-step run.

The separate `--steps 1 --phase-trace` diagnostic logs host-side phase events
under the private output parent `research_phase/` (a sibling of `training/`),
and requests NCCL flight-recorder dumps under the private attempt directory.
Collect both explicitly; the legacy training-tree manifest does not cover the
phase sibling. Host collective exits can be asynchronous and do not establish
device completion. This instrumented diagnostic is not an MFU measurement.
