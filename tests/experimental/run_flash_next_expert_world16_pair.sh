#!/usr/bin/env bash
# Coordinate exactly one guarded phase; never retries or kills unrelated jobs.
set -euo pipefail
: "${FLASH_WORLD16_MASTER_HOST:?master SSH host}"
: "${FLASH_WORLD16_WORKER_HOST:?worker SSH host}"
: "${FLASH_WORLD16_BUNDLE:?node-local /tmp bundle path}"
: "${FLASH_WORLD16_PROOF_SHA256:?synthetic proof sha256}"
: "${FLASH_WORLD16_PHASE:?baseline or placed}"
: "${FLASH_WORLD16_MASTER_ADDR:?master address}"
: "${FLASH_WORLD16_MASTER_PORT:?rendezvous port}"
: "${FLASH_WORLD16_PAIR_STATE:?new controller /tmp directory}"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 "$script_dir/flash_next_expert_world16_pair.py" \
  --master-host "$FLASH_WORLD16_MASTER_HOST" --worker-host "$FLASH_WORLD16_WORKER_HOST" \
  --bundle "$FLASH_WORLD16_BUNDLE" --proof-sha256 "$FLASH_WORLD16_PROOF_SHA256" \
  --phase "$FLASH_WORLD16_PHASE" --master-addr "$FLASH_WORLD16_MASTER_ADDR" \
  --port "$FLASH_WORLD16_MASTER_PORT" --state "$FLASH_WORLD16_PAIR_STATE"
