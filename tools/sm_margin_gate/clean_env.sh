#!/usr/bin/env bash
# torchrun may otherwise inherit the surrounding two-node launcher's rendezvous.
make_torchrun_unset_args() {
  local name
  torchrun_unset_args=()
  for name in NVTE_EXT_MARGIN_SM RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE \
              NODE_RANK GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE GROUP_WORLD_SIZE \
              MASTER_ADDR MASTER_PORT; do
    torchrun_unset_args+=(-u "$name")
  done
  while IFS= read -r name; do
    case "$name" in PET_*|TORCHELASTIC_*) torchrun_unset_args+=(-u "$name");; esac
  done < <(compgen -e)
}
