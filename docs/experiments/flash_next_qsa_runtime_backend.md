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
tail, default-off behavior, pinned-source recognition, and a real pinned
dense-core dispatch. They do not validate GPU kernels, Flex fallback, the real
full model, distributed execution, or performance. No 180B run was performed.
