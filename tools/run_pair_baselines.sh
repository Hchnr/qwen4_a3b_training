#!/usr/bin/env bash
# Sequential baseline runs only; exits on any failure or an occupied GPU lock.
set -euo pipefail
revision=${1:?commit hash prefix required}
prefix=${2:?unique baseline label prefix required}
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
repo="$b/src-$revision"
: "${QWEN35_GATE_GIT_REPO:?Set to the repository containing the committed revision}"
: "${BF16_PY:?Set to the pinned runtime Python}"
[[ "$prefix" =~ ^[[:alnum:]][[:alnum:]._-]*$ ]] || { echo invalid-prefix >&2; exit 2; }
[[ -x "$BF16_PY" && -d "$repo" ]] || { echo missing-snapshot-or-python >&2; exit 2; }
for suffix in a b; do
    label="$prefix-$suffix"
    [[ ! -e "/tmp/qwen35-bf16-PXjBhe/$label" && ! -L "/tmp/qwen35-bf16-PXjBhe/$label" \
       && ! -e "$b/$label.driver" && ! -L "$b/$label.driver" ]] || { echo "label exists: $label" >&2; exit 2; }
done
"$BF16_PY" "$repo/tools/verify_revision_snapshot.py" "$repo" "$QWEN35_GATE_GIT_REPO" "$revision"
for suffix in a b; do
    label="$prefix-$suffix"
    printf 'Starting %s at %s\n' "$label" "$(date -uIs)"
    env -u QWEN35_PAIR_ISOLATION bash "$repo/tools/run_full_model_parity.sh" \
        "$label" "$revision" qwen35_bf16_16128_pair_parity3_baseline
    [[ "$(cat "/tmp/qwen35-bf16-PXjBhe/$label/exit")" == 0 ]] || { echo "invalid exit for $label" >&2; exit 1; }
    printf 'Completed %s at %s\n' "$label" "$(date -uIs)"
done
printf 'Both baselines completed. Do not start candidate before analyzing their comparison.\n'
