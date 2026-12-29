#!/usr/bin/env bash
# Independently audit the exact shortcut config on CPU/Gloo; no GPU or model.
# Use the already validated 60-step audit source, not the live training tree.
set -euo pipefail
if [ "$#" != 6 ]; then
  echo 'usage: audit_shortcut60_node.sh AUDIT_SOURCE_DIR SOURCE_MANIFEST NODE MASTER PORT OUTPUT_ROOT' >&2
  exit 2
fi
source_dir=$1 manifest=$2 node=$3 master=$4 port=$5 out=$6
case "$source_dir:$out" in /tmp/*:/tmp/*) ;; *) echo 'source and output must be node-local /tmp' >&2; exit 2 ;; esac
case "$node" in 0|1) ;; *) exit 2 ;; esac
[[ $port =~ ^[0-9]+$ && $port -ge 1024 && $port -le 65535 ]] || exit 2
[ ! -e "$out" ] || { echo 'output already exists' >&2; exit 2; }
/usr/bin/python3 - "$source_dir" "$manifest" <<'PY'
import hashlib,json,sys
from pathlib import Path
root, manifest = map(Path, sys.argv[1:])
raw = manifest.read_bytes()
if hashlib.sha256(raw).hexdigest() != 'fbf3df233e9d1480a55345d10915850fdf72eee3c6a00dba4bc24aa038137c11':
    raise SystemExit('untrusted 60-step audit source manifest')
entries = json.loads(raw)
if not isinstance(entries, dict) or not entries:
    raise SystemExit('invalid source manifest')
for name, expected in entries.items():
    rel = Path(name)
    if rel.is_absolute() or '..' in rel.parts:
        raise SystemExit('unsafe source path')
    path = root / rel
    if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f'60-step audit source differs: {name}')
PY
mkdir -m 700 "$out"
node_dir="$out/node$node"
mkdir -m 700 "$node_dir"
finish() {
  rc=$?
  trap - EXIT INT TERM HUP
  printf '%s\n' "$rc" > "$node_dir/exit"
  /usr/bin/python3 - "$node_dir" "$out/node$node-manifest.sha256" <<'PY'
import hashlib,sys
from pathlib import Path
root,out=map(Path,sys.argv[1:])
files=sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink())
with out.open('x') as f:
    for path in files:
        with path.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        f.write(f'{digest}  ./{path.relative_to(root)}\n')
PY
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' INT TERM HUP
config="$source_dir/configs/run/flash_next_16gpu_native4k_ga1_shortcut_diagnostic.toml"
bash "$source_dir/tools/flash_native4k/run_cpu_audit_node.sh" "$node" "$master" "$port" \
  "$config" "$node_dir/results" 60 > "$node_dir/audit.log" 2>&1
