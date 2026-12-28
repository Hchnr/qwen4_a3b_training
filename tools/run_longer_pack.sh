#!/usr/bin/env bash
set -euo pipefail

base="${QWEN35_BENCH_BASE:-/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe}"
runner=$1
label=$2
revision=$3
config=$4
archive=$base/src-$revision
local_run=/tmp/qwen35-bf16-PXjBhe/$label
results=$base/results/$label
python=${BF16_PY:?Set BF16_PY to the shared CUDA runtime venv}
driver=$base/$label.driver

test ! -e "$local_run"
test ! -e "$results"
test ! -e "$driver"
test -s "$base/$runner"
test -s "$archive/configs/run/$config.toml"
test -x "$python"

set -o noclobber
exec 8>"$driver"
set +o noclobber
exec >&8 2>&1
echo "host: $(hostname); UTC: $(date -uIs); source: $revision; recipe: $config"

finish() {
    local status=$?
    trap - EXIT
    mkdir -p "$results"
    if [[ -f "$local_run/train.log" ]]; then
        cp -- "$local_run/train.log" "$results/"
    fi
    if [[ -f "$local_run/exit" ]]; then
        cp -- "$local_run/exit" "$results/train.exit"
    fi
    if [[ -d "$local_run/run/trace" ]]; then
        cp -a -- "$local_run/run/trace" "$results/"
    fi
    printf '%s\n' "$status" >"$results/supervisor.exit"
    exit "$status"
}
trap finish EXIT

ulimit -n 65536
export QWEN_SFT_COMPILE_STATS=1 QWEN_SFT_LOADER_STATS=1
bash "$base/$runner" "$label" "$archive" "$config"
test "$(cat "$local_run/exit")" = 0

export PYTHONPATH="$archive/src${PYTHONPATH:+:$PYTHONPATH}"
"$python" "$base/audit.py" "$local_run" "$results/audit.json"
"$python" "$archive/tools/audit_training_run.py" --run "$local_run/run" --out "$results/integrity.json"
"$python" - "$results/integrity.json" <<'PY'
import json
from pathlib import Path
import sys

assert json.loads(Path(sys.argv[1]).read_text())["status"] == "PASS"
PY
QWEN35_AUDIT_BASE="$base" "$python" "$archive/tools/audit_fixed_longer.py" "$label"
