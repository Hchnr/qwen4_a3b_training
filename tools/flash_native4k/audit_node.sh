#!/usr/bin/env bash
# WORLD16 CPU/Gloo data audit; run only after current GPU workload is finished.
# Copies no raw data, binds exact source snapshot, preserves per-node exit/logs.
set -euo pipefail
if [ "$#" != 5 ]; then
  echo 'usage: audit_node.sh BUNDLE reference|candidate NODE MASTER_HOST PORT' >&2
  exit 2
fi
bundle=$1 phase=$2 node=$3 master=$4 port=$5
case "$bundle" in /tmp/*) ;; *) echo 'bundle must be node-local /tmp' >&2; exit 2 ;; esac
case "$node" in 0|1) ;; *) echo 'node must be 0 or 1' >&2; exit 2 ;; esac
case "$phase" in
 reference) config=configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml ;;
 candidate)
  config=${QWEN_FLASH_NATIVE4K_CONFIG:-configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml}
  case "$config" in
    configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml|configs/run/flash_next_16gpu_native4k_ga1_supervised2048_diagnostic.toml) ;;
    *) echo "invalid 4K candidate config" >&2; exit 2 ;;
  esac ;;
 *) echo 'phase must be reference or candidate' >&2; exit 2 ;;
esac
run="$bundle/run" audit="$bundle/audit"
: "${QWEN_FLASH_NATIVE4K_SOURCE_SHA256:?set source audit manifest SHA}"
[[ "$QWEN_FLASH_NATIVE4K_SOURCE_SHA256" =~ ^[0-9a-f]{64}$ ]] || exit 2
/usr/bin/python3 - "$run" "$audit" "$QWEN_FLASH_NATIVE4K_SOURCE_SHA256" <<'PY'
from pathlib import Path
import sys
run, audit, sha = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(run))
from native4k_admission import verify_source
verify_source(audit, run, sha)
PY
node_dir="$audit/$phase/node$node"
mkdir -p "$audit/$phase"
mkdir "$node_dir" || { echo 'audit phase/node already exists' >&2; exit 2; }
finish() {
  rc=$?
  trap - EXIT INT TERM HUP
  printf '%s\n' "$rc" > "$node_dir/exit"
  /usr/bin/python3 - "$node_dir" "$audit/$phase-node$node-manifest.sha256" <<'PY'
import hashlib, sys
from pathlib import Path
root, output = map(Path, sys.argv[1:])
files = sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink())
with output.open('x') as out:
    for path in files:
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        out.write(f'{digest}  ./{path.relative_to(root)}\n')
PY
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' INT TERM HUP
bash "$run/tools/flash_native4k/run_cpu_audit_node.sh" "$node" "$master" "$port" \
  "$run/$config" "$node_dir/results" 4 > "$node_dir/audit.log" 2>&1
