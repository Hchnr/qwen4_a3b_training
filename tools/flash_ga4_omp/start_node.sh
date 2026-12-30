#!/usr/bin/env bash
set -euo pipefail
node=$1
run=/tmp/flash-ga4-omp8-a02/run
audit=/tmp/flash-ga4-omp8-a02/audit
initial=/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training/outputs/flash-next.bbCEKuZ4/runs/flash-next-180b-unverified.8Xvj5GX3
case "$node" in 0|1) ;; *) exit 2;; esac
python3 - "$run" "$node" <<'PYGATE'
import hashlib,json,sys,time
from pathlib import Path
run=Path(sys.argv[1]);node=int(sys.argv[2]);p=run/f'fresh-preflight-node{node}.json'
x=json.loads(p.read_text());i=x['identity'];h=hashlib.sha256((run/'source.sha256').read_bytes()).hexdigest()
assert x['status']=='PASS' and x['training_authorization'] is False and x['node']==node
assert i['source_sha256']==h and i['ga']==4 and i['qsa_mode']==1 and i['session']=='ga4-omp8-a02'
assert 0 <= time.time_ns()-x['wall_time_ns'] < 600_000_000_000
PYGATE
IFS= read -r token < "$run/diagnostic-peer-token"
[[ "$token" =~ ^[0-9a-f]{64}$ ]] || exit 2
export QWEN_FLASH_GA_AUDIT_ROOT="$audit"
export QWEN_FLASH_GA_SOURCE_SHA256=685a8c16a2dc0ee4f5e23420dcce72477a09b69c4d3402942cc410890d391eb2
export QWEN_FLASH_GA_NODE0_SHA256=50698765c25be89e0dc239606efa408c8a924c40b072413bf61ec25deea38c75
export QWEN_FLASH_GA_NODE1_SHA256=c95581be049af76c1b614caa4c87236420209d19066b9281130629a4f252ad35
export QWEN_FLASH_MFU_INTERVAL=1 QWEN_FLASH_MFU_WINDOW=10:59 QWEN_FLASH_MFU_SESSION=ga4-omp8-a02
export QWEN_FLASH_QSA_DENSE_IMPLICIT=1 QWEN_FLASH_DIAGNOSTIC_OMP_THREADS=8
exec bash "$run/train_node.sh" "$run" "$node" diagnostic 39077 "$initial/checkpoint" "$initial/verified-import-proof.json" \
 configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml "$token" 60
