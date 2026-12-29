# Three-source advancing data diagnostic

`data.mode = "fixed_advance"` cycles the selected source list, while advancing each
rank/source/worker cursor through deterministically sharded windows. It does not
turn on weighted-mode image augmentation, memoize the repeated fixed-mode samples,
skip media errors, or truncate oversized sequences. The 2K config rejects a
sample that exceeds the encoder or pack budget. This is a different data workload
from the repeating fixed benchmark; GPU timings and MFU must be reported separately.

The data-only audit needs the same source/config on each node and an idle resource
window: it performs real media decoding, requires host memory, and does not run a
model or measure MFU. Use the pinned runtime and package environment. Set
`CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and prepend this checkout's `src`
and the pinned Megatron checkout to `PYTHONPATH`.

First run one process with `torch.distributed.run --standalone --nproc-per-node=1`
and `--single-rank-smoke`; this changes the audit's GBS to four only for WORLD1.
Then run two node-local eight-process launchers with WORLD16 and distinct local
output directories, using the same rendezvous address and port. Pass the config
`configs/run/flash_next_16gpu_2k_fixed_advance_ga4.toml`, an empty/new output
folder and `--steps 2` to `tools/flash_fixed_advance/audit_data.py`. Check all 16
rank JSONL files, launcher exit codes, and any failure events. The audit checks
all preserved sample token/label/mask slices and image patches, document and loss
boundaries, no repeated source/epoch/index across ranks, and replays step 2 from a
saved step-1 cursor. A failed window, inaccessible media, or budget error fails the
audit; two updates do not establish that the full source has no oversized samples.
An isolated WORLD16 GPU run with at least 50 steady successful steps, original
trace/route counters and the same model-FLOP estimator remains necessary for MFU.
