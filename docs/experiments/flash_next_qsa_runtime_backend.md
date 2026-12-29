# Experimental QSA runtime dispatch observations

This isolated candidate is based on `4d7121f`; the relevant baseline QSA and
runtime files match the 60-step snapshot. It records extra per-rank microbatch data
only when the existing `QWEN_FLASH_MFU_INTERVAL` audit is active. The default
is off and adds a Python/ContextVar call, but no extra GPU tensor operations or
synchronizations. Its effect on `torch.compile` has not been validated.

The observer runs after the actual QSA core Python call returns. It records
query/key/value shapes, packed physical rows, input nonpadding/padding rows,
MTP position-count upper bounds inferred from valid lengths, and causal pair **upper bounds**
inferred from those lengths. `actual_main_attention_pairs` and
`executed_kernel_pairs` remain null. The existing QSA-KL selected/teacher
counts are not reclassified as main-attention pair counts.

Dispatch classification requires the pinned Megatron `qsa.py` SHA256, loaded
method code objects matching a fresh compilation of that source, and unwrapped
methods; pre- and post-call checks must agree. Any forward hook, changed selection,
unsupported file, method, selection, config, or source read failure becomes
`unknown`. This assumes no
concurrent mutation of configuration/selection or called helper functions.
Labels are control-flow inference, not proof of GPU kernel execution:

* `dense_core_path`: pinned control flow selected its dense core, whose
  internal GPU backend remains unobserved.
* `dense_masked_sdpa_path`: pinned control flow selected dense masked SDPA;
  SDPA's actual GPU backend remains unobserved.
* `flex_path_returned`: a >4096-row Flex call returned, where the pinned
  Python path would re-raise the known compilation failure rather than
  silently falling back. This is not a GPU kernel trace.
* `unknown_flex_or_dense_fallback`: a Flex call of at most 4096 rows returned;
  the pinned implementation can silently use dense-masked fallback. The 2K
  recipe may fall here and must not be reported as confirmed Flex.

No upstream attention method is wrapped, patched or rebound. First sampled
use reads and hashes the pinned local source once; every sampled call adds
Python metadata work and stores a small record. The existing audit itself
performs GPU scalar reductions and synchronization. Total sampling overhead
has not been measured; these records are not a performance benchmark and the
status remains `INCOMPLETE` with MFU unset. Actual pair counts, backend kernel
traces, execution/gradient FLOP calibration and recomputation remain missing.

CPU tests exercise classified branches, unsupported inputs, padding and MTP
tail, default-off behavior, and pinned-source recognition. A historical test
on master called the real pinned `QSACoreAttention.forward` but supplied a
tiny substitute CPU dense module and fake configuration; it did not run the
real TE dense core or a GPU kernel. The test was performed before the later
code-object checks, using the `c7b4a60` candidate. On that node the logs
`/tmp/flash-next-qsa-backend.jLDXdJu2/pytest-real-dense.log` and
`pytest-final.log` report 8 and 17 pytest passes respectively. The pinned
`qsa.py` hash was `b99ef4b07bc97232bbd4dd2cd5bcd99fb8b62c29f1227a3076f4f2c2ef406fab`;
the committed `c7b4a60` test file hash is
`46bd68b5147ec4b22bcd5093e611c52b75dd6ef612348027ad63d01776e040c9`.
The test-time copy was not separately hash-archived and has since been updated;
the historical log does not independently establish the exact test-input SHA.
This is not a test of the later candidate, GPU kernels, Flex fallback, the real
full model, distributed execution, or performance. No 180B run was performed.

The recorded master invocation used the recovery venv's Python with
`CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and
`PYTHONPATH=/tmp/flash-next-qsa-backend.jLDXdJu2/src:/tmp/qwen4-kickoff-megatron:/tmp/flash-next-memory-diag-test.u5NoUjjG/deps`,
running `python -m pytest -q --disable-warnings` on the QSA-backend, MFU-runtime,
and QSA-native unit files. The former node-local source copy was later updated.
