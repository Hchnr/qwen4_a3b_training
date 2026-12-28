#!/usr/bin/env bash
set -euo pipefail
runner=$(cd "$(dirname "$0")/../.." && pwd)/tools/allocator_retry/run_pair.sh
export BF16_PY=/bin/false QWEN35_GATE_GIT_REPO=/nonexistent
expect2() {
 local rc=0
 "$@" >/dev/null 2>&1 || rc=$?
 if [[ "$rc" != 2 ]]; then printf 'expected exit 2, got %s\n' "$rc" >&2; exit 1; fi
}
expect2 bash "$runner" invalid "guard-test-$$"
export QWEN35_PARITY_DIR=/tmp/forbidden-diagnostic
expect2 bash "$runner" 0000000000000000000000000000000000000000 "guard-test-$$"
test ! -e "/tmp/qwen35-bf16-PXjBhe/guard-test-$$-off"
echo 'allocator runner preflight negative checks PASS'
