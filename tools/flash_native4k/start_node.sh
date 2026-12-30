#!/usr/bin/env bash
# One node of the b759-derived 4K GA2 12- or 60-step no-save diagnostic.
# Fresh data, source/proof, both-node preflights and resource locks are required.
set -euo pipefail
if [ "$#" -ne 7 ]; then
  echo 'usage: start_node.sh RUN_DIR NODE MASTER_PORT INIT PROOF TOKEN_FILE STEPS(12|60)' >&2
  exit 2
fi
run=$1 node=$2 port=$3 init=$4 proof=$5 token_file=$6 steps=$7
case "$steps" in 12|60) ;; *) echo 'steps must be 12 or 60' >&2; exit 2 ;; esac
case "$node" in 0|1) ;; *) echo 'invalid node' >&2; exit 2 ;; esac
case "$run" in /tmp/*) ;; *) echo 'run must be node-local /tmp' >&2; exit 2 ;; esac
[ "$(realpath -e "$run")" = "$run" ] || { echo 'run must be canonical' >&2; exit 2; }
init=$(realpath -e "$init"); proof=$(realpath -e "$proof")
[ -f "$token_file" ] || { echo 'fresh peer token is required' >&2; exit 2; }
IFS= read -r token < "$token_file" || exit 2
[[ "$token" =~ ^[0-9a-f]{64}$ ]] || { echo 'invalid peer token' >&2; exit 2; }
: "${QWEN_FLASH_B759_MANIFEST_SHA256:?missing source manifest SHA}"
: "${QWEN_FLASH_B759_PROOF_SHA256:?missing proof SHA}"
: "${QWEN_FLASH_B759_SESSION:?missing unique session}"
: "${QWEN_FLASH_AUDIT_SESSION:?missing fresh audit session}"
: "${QWEN_FLASH_AUDIT_NOT_BEFORE_UTC:?missing audit creation time}"
[ "$QWEN_FLASH_AUDIT_SESSION" = "$QWEN_FLASH_B759_SESSION" ] || { echo 'audit session differs from run session' >&2; exit 2; }
: "${QWEN_FLASH_GA2_AUDIT_ROOT:?missing GA2 audit root}"
: "${QWEN_FLASH_GA2_SOURCE_SHA256:?missing source audit SHA}"
: "${QWEN_FLASH_GA2_GA1_NODE0_SHA256:?missing GA1 node0 SHA}"
: "${QWEN_FLASH_GA2_GA1_NODE1_SHA256:?missing GA1 node1 SHA}"
: "${QWEN_FLASH_GA2_GA2_NODE0_SHA256:?missing GA2 node0 SHA}"
: "${QWEN_FLASH_GA2_GA2_NODE1_SHA256:?missing GA2 node1 SHA}"
: "${QWEN_FLASH_B759_PREFLIGHT0:?missing node0 preflight}"
: "${QWEN_FLASH_B759_PREFLIGHT1:?missing node1 preflight}"
: "${QWEN_FLASH_B759_PREFLIGHT0_SHA256:?missing node0 preflight SHA}"
: "${QWEN_FLASH_B759_PREFLIGHT1_SHA256:?missing node1 preflight SHA}"
export FLASH_PERF_OUTPUT="$(dirname "$run")/perf-output"
export FLASH_ALLOCATOR_OUTPUT="$FLASH_PERF_OUTPUT/allocator"
export FLASH_PERF_NVTX=0 FLASH_PERF_TEARDOWN=1
if [ "$steps" = 60 ]; then export FLASH_PERF_FIRST=60 FLASH_PERF_LAST=60
else export FLASH_PERF_FIRST=9 FLASH_PERF_LAST=11; fi
export FLASH_ALLOCATOR_BOUNDARY_MODE=reclaim QWEN_FLASH_HEAD_RECOMPUTE=1
export QWEN_FLASH_CE_CHUNK_TOKENS=64 QWEN_FLASH_MFU_INTERVAL=1
if [ "$steps" = 60 ]; then
  export QWEN_FLASH_MFU_WINDOW=10:59 QWEN_FLASH_MFU_SESSION="$QWEN_FLASH_B759_SESSION"
else
  unset QWEN_FLASH_MFU_WINDOW QWEN_FLASH_MFU_SESSION
fi
[ -d "$FLASH_ALLOCATOR_OUTPUT" ] && [ -d "$FLASH_PERF_OUTPUT/teardown" ] || {
  echo 'fresh local allocator and teardown directories are required' >&2; exit 2;
}
exec /usr/bin/python3 "$run/tools/flash_next_subreap_diagnostic.py" \
  --output "$(dirname "$run")/outer-node$node.log" \
  --result "$(dirname "$run")/subreaper-node$node.json" --timeout-seconds 14400 -- \
  /bin/bash "$run/train_node.sh" "$run" "$node" diagnostic "$port" "$init" "$proof" \
  configs/run/flash_next_16gpu_native4k_ga2_diagnostic.toml "$token" "$steps"
