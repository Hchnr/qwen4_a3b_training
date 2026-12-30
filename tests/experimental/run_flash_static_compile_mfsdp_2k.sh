#!/usr/bin/env bash
# Opt-in synthetic diagnostic only. Run as the leader of a new process group.
set -u -o pipefail
if [[ $# != 3 ]]; then
  echo 'usage: setsid bash BUNDLE/runner.sh BUNDLE /tmp/NEW_OUTPUT MANIFEST_SHA256' >&2
  exit 2
fi
bundle=$1
state=$2
manifest=$3
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
[[ "$manifest" =~ ^[0-9a-f]{64}$ ]] || { echo INVALID_MANIFEST; exit 2; }
[[ "$bundle" == /tmp/* && "$state" == /tmp/* ]] || { echo LOCAL_TMP_REQUIRED; exit 2; }
[[ ! -L "$bundle" && -d "$bundle" && ! -e "$state" && ! -L "$state" ]] || { echo INVALID_PATH; exit 2; }
[[ "$(realpath -- "$bundle")" == "$bundle" && "$(realpath -m -- "$state")" == "$state" ]] || { echo INVALID_PATH; exit 2; }
[[ "$(dirname -- "$bundle")" == /tmp && "$(dirname -- "$state")" == /tmp ]] || { echo DIRECT_TMP_CHILD_REQUIRED; exit 2; }
[[ "$(sha256sum "$bundle/source.sha256" | cut -d ' ' -f 1)" == "$manifest" ]] || { echo MANIFEST_MISMATCH; exit 2; }
[[ "$$" == "$(ps -o pgid= -p $$ | tr -d ' ')" ]] || { echo BAD_PROCESS_GROUP; exit 2; }
mkdir -m 700 -- "$state" || exit 2
for path in /tmp/qwen-flash-next-gpu23.lock /tmp/qwen-expert-retain-gpu2.lock /tmp/qwen-expert-retain-gpu3.lock /tmp/qwen-flash-next-gpu2.lock /tmp/qwen-flash-next-gpu3.lock /tmp/qwen-qsa-gpu2.lock /tmp/qwen-qsa-gpu3.lock /tmp/qwen-offset-gpu2.lock /tmp/qwen-offset-gpu3.lock /tmp/qwen-overlap-world4-gpu2.lock /tmp/qwen-overlap-world4-gpu3.lock; do
  exec {fd}>>"$path" || exit 2
  flock -n "$fd" || { echo "LOCK_BUSY $path"; exit 2; }
done
# The inner guard obtains selective GPU2/3 locks, checks target NVML ownership,
# verifies source/runtime, supervises the two ranks, and holds locks to ECHILD.
if ! awk '/^MemAvailable:/ {exit !($2 > 16777216)}' /proc/meminfo; then echo HOST_MEMORY_LOW; exit 2; fi
if ! awk '/^some / {split($2,a,"=");exit !(a[2]<10)}' /proc/pressure/io; then echo IO_PRESSURE_HIGH; exit 2; fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
kind=$(cat "$bundle/kind.txt")
case "$kind" in model) arms=(a1 a2 b1 b2);; stream) arms=(a1);; *) echo INVALID_KIND; exit 2;; esac
for arm in "${arms[@]}"; do
  case "$arm" in a1) port=29542;; a2) port=29543;; b1) port=29544;; b2) port=29545;; esac
  echo "BEGIN_${arm} $(date -u -Iseconds)"
  bash "$bundle/guard/start.sh" "$state/$arm" "$port" "$manifest" >"$state/$arm-launch.log" 2>&1
  rc=$?
  echo "$rc" > "$state/$arm-launch.exit"
  echo "END_${arm} $rc $(date -u -Iseconds)"
  if [[ "$rc" != 0 ]]; then echo ARM_FAILED; exit "$rc"; fi
done
if [[ "$kind" == stream ]]; then
  "$python" - "$state" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])/'a1'
expected={(a,b,c) for a in (False,True) for b in (False,True) for c in (False,True)}
for rank in (0,1):
 data=json.loads((p/f'rank-{rank}-stream-contract.json').read_text())
 rows=data['rows']
 if (data['rank']!=rank or data['world']!=2 or data['status']!='PASS' or len(rows)!=8
     or {(r['enabled'],r['as_numpy'],r['record_stream']) for r in rows}!=expected
     or any(r['pass'] is not True for r in rows)):
  raise SystemExit('stream contract report failed')
print('STREAM_CONTRACT_PASS')
PY
  rc=$?
  echo "$rc" > "$state/stream-gate.exit"
  exit "$rc"
fi
export PYTHONPATH="$bundle/src"
"$python" "$bundle/src/flash_static_compile_gate.py" "$state/a1" "$state/a2" "$state/b1" "$state/b2" >"$state/gate.json" 2>"$state/gate.stderr"
rc=$?
echo "$rc" > "$state/gate.exit"
echo "GATE_EXIT $rc $(date -u -Iseconds)"
exit "$rc"
