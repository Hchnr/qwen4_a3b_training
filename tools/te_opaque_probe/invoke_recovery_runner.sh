#!/usr/bin/env bash
# The shared recovery runner may intentionally be mode 0644. Never chmod it.
set -euo pipefail
if (( $# == 0 )); then
  echo "expected a recovery runner path" >&2
  exit 64
fi
exec env -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
  -u PET_NNODES -u NODE_RANK -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE bash "$@"
