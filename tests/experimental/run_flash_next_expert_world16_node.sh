#!/usr/bin/env bash
# This entry point never starts ranks itself: the guarded runner owns locks,
# cgroup monitoring, subprocess cleanup and coordinator handshake.
set -euo pipefail
: "${FLASH_WORLD16_BUNDLE:?node-local /tmp bundle}"
: "${FLASH_WORLD16_PROOF_SHA256:?expected synthetic proof SHA256}"
: "${FLASH_WORLD16_PHASE:?baseline or placed}"
: "${FLASH_WORLD16_NODE_RANK:?0 or 1}"
: "${FLASH_WORLD16_MASTER_ADDR:?master address}"
: "${FLASH_WORLD16_MASTER_PORT:?rendezvous port}"
: "${FLASH_WORLD16_SESSION:?coordinator random session ID}"
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
exec "$python" "$FLASH_WORLD16_BUNDLE/flash_next_expert_world16_guard.py" \
  --bundle "$FLASH_WORLD16_BUNDLE" --proof-sha256 "$FLASH_WORLD16_PROOF_SHA256" \
  --node "$FLASH_WORLD16_NODE_RANK" --phase "$FLASH_WORLD16_PHASE" --session "$FLASH_WORLD16_SESSION" \
  --master-addr "$FLASH_WORLD16_MASTER_ADDR" --port "$FLASH_WORLD16_MASTER_PORT"
