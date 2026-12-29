#!/usr/bin/env bash
# Raw native 4K GA1, 60-step no-save MFU diagnostic; preparation only.
# Requires separately created resource admissions, proof preflight and real
# WORLD16 data evidence on both nodes. The caller coordinates simultaneous start.
set -euo pipefail
if [ "$#" -ne 6 ]; then
  echo 'usage: start_node.sh RUN_DIR NODE MASTER_PORT INIT PROOF TOKEN_FILE' >&2
  exit 2
fi
run=$1 node=$2 port=$3 init=$4 proof=$5 token_file=$6
case "$node" in 0|1) ;; *) echo 'invalid node' >&2; exit 2 ;; esac
case "$run" in /tmp/*) ;; *) echo 'run must be a node-local /tmp bundle' >&2; exit 2 ;; esac
[ -f "$token_file" ] || { echo 'fresh peer token is required' >&2; exit 2; }
IFS= read -r token < "$token_file" || exit 2
[[ "$token" =~ ^[0-9a-f]{64}$ ]] || { echo 'invalid peer token' >&2; exit 2; }
: "${QWEN_FLASH_NATIVE4K_AUDIT_ROOT:?missing 4K audit root}"
: "${QWEN_FLASH_NATIVE4K_SOURCE_SHA256:?missing source audit SHA}"
: "${QWEN_FLASH_NATIVE4K_REFERENCE_NODE0_SHA256:?missing reference node0 SHA}"
: "${QWEN_FLASH_NATIVE4K_REFERENCE_NODE1_SHA256:?missing reference node1 SHA}"
: "${QWEN_FLASH_NATIVE4K_CANDIDATE_NODE0_SHA256:?missing candidate node0 SHA}"
: "${QWEN_FLASH_NATIVE4K_CANDIDATE_NODE1_SHA256:?missing candidate node1 SHA}"
: "${QWEN_FLASH_MFU_SESSION:?set a unique MFU session name}"
config=${QWEN_FLASH_NATIVE4K_CONFIG:-configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml}
case "$config" in
  configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml|configs/run/flash_next_16gpu_native4k_ga1_supervised2048_diagnostic.toml) ;;
  *) echo "invalid 4K config" >&2; exit 2 ;;
esac
export QWEN_FLASH_MFU_INTERVAL=1 QWEN_FLASH_MFU_WINDOW=10:59
exec bash "$run/train_node.sh" "$run" "$node" diagnostic "$port" "$init" "$proof" \
  "$config" "$token" 60
