#!/usr/bin/env bash
# Start ONE matching phase on both nodes. Never retries or kills other jobs.
# Before placed, this script checks both baseline exit files; collect/compare
# only after both placed exits are 0. Caller must coordinate the 16-GPU slot.
set -euo pipefail
: "${FLASH_WORLD16_MASTER_HOST:?e.g. root@172.24.142.49}"
: "${FLASH_WORLD16_WORKER_HOST:?e.g. root@172.24.245.158}"
: "${FLASH_WORLD16_BUNDLE:?same node-local /tmp path on both nodes}"
: "${FLASH_WORLD16_PROOF_SHA256:?verified synthetic proof SHA256}"
: "${FLASH_WORLD16_PHASE:?baseline or placed}"
: "${FLASH_WORLD16_MASTER_ADDR:?master rendezvous IP}"
: "${FLASH_WORLD16_MASTER_PORT:?unique rendezvous port}"
: "${FLASH_WORLD16_PAIR_STATE:?new controller /tmp directory}"
for host in "$FLASH_WORLD16_MASTER_HOST" "$FLASH_WORLD16_WORKER_HOST"; do
  [[ "$host" =~ ^[A-Za-z0-9_.@:-]+$ ]] || { echo 'invalid host' >&2; exit 2; }
done
[[ "$FLASH_WORLD16_BUNDLE" =~ ^/tmp/[A-Za-z0-9_./-]+$ && "$FLASH_WORLD16_BUNDLE" != *..* ]] || exit 2
[[ "$FLASH_WORLD16_PAIR_STATE" =~ ^/tmp/[A-Za-z0-9_./-]+$ && "$FLASH_WORLD16_PAIR_STATE" != *..* ]] || exit 2
[[ "$FLASH_WORLD16_PROOF_SHA256" =~ ^[a-f0-9]{64}$ ]] || exit 2
[[ "$FLASH_WORLD16_MASTER_ADDR" =~ ^[A-Za-z0-9.:-]+$ ]] || exit 2
[[ "$FLASH_WORLD16_MASTER_PORT" =~ ^[0-9]+$ ]] || exit 2
case "$FLASH_WORLD16_PHASE" in baseline|placed) ;; *) exit 2;; esac
mkdir -m 700 "$FLASH_WORLD16_PAIR_STATE"  # no clobber or implicit restart
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
for host in "$FLASH_WORLD16_MASTER_HOST" "$FLASH_WORLD16_WORKER_HOST"; do
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "$python '$FLASH_WORLD16_BUNDLE/flash_next_expert_world16_bundle.py' verify --bundle '$FLASH_WORLD16_BUNDLE' --proof-sha256 '$FLASH_WORLD16_PROOF_SHA256' --megatron /tmp/qwen4-kickoff-megatron"
done
if [[ "$FLASH_WORLD16_PHASE" == placed ]]; then
  ssh -o BatchMode=yes "$FLASH_WORLD16_MASTER_HOST" "test \"\$(cat '$FLASH_WORLD16_BUNDLE/node0_baseline/exit')\" = 0"
  ssh -o BatchMode=yes "$FLASH_WORLD16_WORKER_HOST" "test \"\$(cat '$FLASH_WORLD16_BUNDLE/node1_baseline/exit')\" = 0"
fi
start_node() {
  local host=$1 rank=$2 logfile=$3
  ssh -o BatchMode=yes "$host" "env FLASH_WORLD16_BUNDLE='$FLASH_WORLD16_BUNDLE' FLASH_WORLD16_PROOF_SHA256='$FLASH_WORLD16_PROOF_SHA256' FLASH_WORLD16_PHASE='$FLASH_WORLD16_PHASE' FLASH_WORLD16_NODE_RANK='$rank' FLASH_WORLD16_MASTER_ADDR='$FLASH_WORLD16_MASTER_ADDR' FLASH_WORLD16_MASTER_PORT='$FLASH_WORLD16_MASTER_PORT' bash '$FLASH_WORLD16_BUNDLE/run_flash_next_expert_world16_node.sh'" > "$logfile" 2>&1
}
printf 'Starting phase %s on both nodes; inspect local node logs and exit files on failure.\n' "$FLASH_WORLD16_PHASE"
start_node "$FLASH_WORLD16_MASTER_HOST" 0 "$FLASH_WORLD16_PAIR_STATE/master.log" & p0=$!
start_node "$FLASH_WORLD16_WORKER_HOST" 1 "$FLASH_WORLD16_PAIR_STATE/worker.log" & p1=$!
set +e
wait "$p0"; r0=$?
wait "$p1"; r1=$?
set -e
printf '%s\n' "$r0" > "$FLASH_WORLD16_PAIR_STATE/master_ssh.exit"
printf '%s\n' "$r1" > "$FLASH_WORLD16_PAIR_STATE/worker_ssh.exit"
printf 'SSH exits: master=%s worker=%s\n' "$r0" "$r1"
[[ "$r0" == 0 && "$r1" == 0 ]] || exit 1
ssh -o BatchMode=yes "$FLASH_WORLD16_MASTER_HOST" "test \"\$(cat '$FLASH_WORLD16_BUNDLE/node0_${FLASH_WORLD16_PHASE}/exit')\" = 0"
ssh -o BatchMode=yes "$FLASH_WORLD16_WORKER_HOST" "test \"\$(cat '$FLASH_WORLD16_BUNDLE/node1_${FLASH_WORLD16_PHASE}/exit')\" = 0"
printf 'Both node phase exits are 0; do not conflate this with cross-run numerical comparison.\n'
