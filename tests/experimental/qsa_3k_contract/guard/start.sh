#!/usr/bin/env bash
# One fresh, node-local, explicitly pinned two-GPU 3K QSA diagnostic.
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo 'usage: start.sh /tmp/new-output PORT SOURCE_MANIFEST_SHA256' >&2
  exit 2
fi
out=$1
port=$2
manifest=$3
case "$out" in /tmp/*) ;; *) echo 'output must be under /tmp' >&2; exit 2;; esac
[[ "$manifest" =~ ^[0-9a-f]{64}$ ]] || { echo 'invalid manifest digest' >&2; exit 2; }
[[ "$port" =~ ^[0-9]+$ ]] && [ "$port" -ge 1024 ] && [ "$port" -le 65535 ] || { echo 'invalid port' >&2; exit 2; }
script_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
bundle=$(cd -- "$script_dir/.." && pwd -P)
mkdir -m 700 -- "$out"
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1
printf 'OMP_TINY_OUTPUT=%s\n' "$out"
exec /usr/bin/python3 "$script_dir/dual_guard.py" --script "$bundle/probe.py" --out "$out" \
  --manifest-sha256 "$manifest" --port "$port" --timeout 900 --node 0 --gpus 2,3
