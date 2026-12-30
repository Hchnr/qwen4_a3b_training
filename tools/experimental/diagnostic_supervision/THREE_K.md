# 3K standalone research adapter

Status: **partial integration, not an admitted launcher**. Do not start a run
from these files alone. `flash_next_stage4_three_k_train_node.sh` preserves the
existing node guard, peer and resource observers, but it requires an independent
two-node admission and an immutable node-local bundle before execution. The
existing GA4 resource/proof preflight and GA4 data audit are not 3K admission.

The bundle must contain the existing watchdog, its node-local monitors, peer
watch, reaper, rank gate and finish/collection utilities. Bind every file in its
`source.sha256` manifest, including all Python files under `src/qwen_sft/` and
`tools/` and the 3K config. The guarded command now targets
`tools.flash_next_stage4_three_k_rank`. The 3K provider performs fresh private
data capture, identity agreement and QSA admission after verified import and
before the first batch. A source/proof/resource preflight and authenticated
two-node exchange must run before the node script; the script's legacy marker
existence checks by themselves do not provide that authentication.

The 3K proof checker `tools.flash_next_stage4_three_k_proof_check` uses the
original import proof and verifies the no-save BF16 recipe; its production
invocation and two-node preflight still require integration and a pinned runtime
smoke. Pairing receipts are intentionally absent for this standalone B arm.

Run contract: `QWEN_THREE_K_VARIANT=B`,
`QWEN_THREE_K_COMPARISON=single_arm`, `QWEN_THREE_K_STEPS=60`, an identical
fresh 64-hex `QWEN_THREE_K_NONCE`, explicit
`QWEN_FLASH_QSA_DENSE_IMPLICIT=0` or `1`,
`QWEN_FLASH_QSA_PRECAST_TEACHER=0`, and `QWEN_FLASH_MFU_INTERVAL=1`.
Do not set the legacy MFU window/session or a paired receipt descriptor. The
same verified logical first update is repeated for this diagnostic, not 60
different batches. Measure actual effective tokens and full step wall time,
including data checks and added synchronization; incomplete QSA/backend or
trace evidence means MFU remains incomplete. This adapter has not passed a
real WORLD16 3K training run or established a throughput result.
