#!/usr/bin/env bash
set -u -o pipefail
node=$1
run=/tmp/flash-ga4-omp8-a02/run
export FLASH_FINAL_RUN="$run" FLASH_INITIAL_DIR=/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training/outputs/flash-next.bbCEKuZ4/runs/flash-next-180b-unverified.8Xvj5GX3
export QWEN_FLASH_QSA_DENSE_IMPLICIT=1 QWEN_FLASH_DIAGNOSTIC_OMP_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$run/src:/tmp/qwen4-kickoff-megatron" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
(
  taskset -c 32-47 "$python" "$run/proof-check.py" || exit $?
  taskset -c 32-47 "$python" - <<'PY' || exit $?
import os,torch
from qwen_sft.config import load_run_settings
from qwen_sft.megatron.flash_next.diagnostic_threads import requested_diagnostic_threads,verify_actual_threads
s=load_run_settings(os.environ['FLASH_FINAL_RUN']+'/configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
t=requested_diagnostic_threads();verify_actual_threads(t,torch)
assert t==8 and s.sft.sequence_length==2048 and s.train.global_batch_size==64 and s.train.micro_batch_size==1
assert (s.parallel.tp,s.parallel.pp,s.parallel.cp,s.parallel.ep,s.parallel.etp)==(1,1,1,8,1) and s.gradient_accumulation(16)==4
print('OMP ACTUAL THREADS AND GA4 CONFIG PASS',t,torch.get_num_threads())
PY
) > /tmp/flash-ga4-omp8-a02/proof-node${node}.log 2>&1
rc=$?
printf '%s\n' "$rc" > /tmp/flash-ga4-omp8-a02/proof-node${node}.exit
exit "$rc"
