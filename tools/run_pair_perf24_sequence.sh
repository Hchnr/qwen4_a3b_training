#!/usr/bin/env bash
# Explicitly sequenced matched control followed by paired performance screen.
set -euo pipefail
revision=${1:?committed revision required}
prefix=${2:?unique node-local label prefix required}
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$b/src-$revision"
: "${BF16_PY:?pinned shared runtime python required}"
: "${QWEN35_GATE_GIT_REPO:?isolated git repository required}"
[[ "$prefix" =~ ^[[:alnum:]][[:alnum:]._-]*$ && -f "$repo/tools/run_pair_perf24.sh" ]] || exit 2
for suffix in control paired; do
  for target in "/tmp/qwen35-bf16-PXjBhe/$prefix-$suffix" "$b/results/$prefix-$suffix" "$b/$prefix-$suffix.driver" "$b/$prefix-$suffix-longer-audit"; do
    [[ ! -e "$target" && ! -L "$target" ]] || { echo "output already exists: $target" >&2; exit 2; }
  done
done
export PYTHONDONTWRITEBYTECODE=1
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
printf 'Starting matched control %s at %s\n' "$prefix-control" "$(date -uIs)"
bash "$repo/tools/run_pair_perf24.sh" "$revision" "$prefix-control" baseline
printf 'Control and original-pack audits passed. Starting paired %s at %s\n' "$prefix-paired" "$(date -uIs)"
bash "$repo/tools/run_pair_perf24.sh" "$revision" "$prefix-paired" paired
printf 'Both performance screens finished. Numerical equivalence remains inconclusive.\n'
