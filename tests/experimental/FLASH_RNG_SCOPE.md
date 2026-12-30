# Native long-pack RNG localization, 2026-12-30

No GPU was used for this investigation. The archived WORLD2 `23293ac` A/A
passed and A/B failed. Within each rank, the initial CPU, CUDA and three named
Megatron tracker hashes matched between the two paths. During GA4, the default
CUDA hash changed at each of four forward boundaries; it did not change at
the captured backward or gradient-finalization boundaries. The first short
forward and the single long forward ended at the same CUDA hash. CPU and the
three named tracker hashes matched after the full A/B comparison. A hash
change does not reveal the number of random draws or their consumers.

Static candidates, not conclusions:

* QSA's dense child was observed on all 13 tiny QSA calls per forward. Its
  dense child is built via the configured backend in the pinned layer spec.
  The *training venv's* Transformer Engine `backends.py` passes `rng_gen=None`
  in its fused attention path; that venv's `cpp_extensions/fused_attn.py`
  describes None as the default CUDA generator. QSA enforces attention
  dropout zero, but source inspection alone does not establish whether a
  particular native backend consumes generator state at zero dropout. The
  existing `DENSE_CORE_OBSERVED` evidence does not identify TE's chosen fused,
  FlashAttention or unfused backend.
* The tiny script explicitly sets language hidden/attention dropout to zero;
  pinned `get_vision_model_config` separately sets both vision probabilities
  to zero. The MoE
  router source has optional input jitter, random balancing and forced biased
  paths; their TransformerConfig defaults are None, False and None, but the
  actual resolved model values were not recorded in the archived attempt.
  FSDP pre/post hooks, fused extensions and lazy runtime setup remain candidates
  until separately observed. Ordinary Python source
  search cannot exclude random-number use inside a compiled CUDA extension.
* The known visual RoPE lazy buffer was initialized with the native grid
  method before comparison and verified to preserve RNG and other parameters.
  That rules out this one buffer's initialization as the observed later
  forward-boundary advance; it does not rule out unrelated lazy initialization.

`flash_rng_scope_observer.py` is an **opt-in** read-only module-hook
prototype, not installed in the production recipe. The tiny guarded pair may
enable it with `--rng-scope 1`. Its A/A reference has no observer and its A/A
candidate has the observer, both using identical original batches. The gate
requires the unmodified RNG/route/buffer/numeric tests plus complete observer
scope coverage; only a clean independent audit permits A/B, where both paths
have observers. Thus A/A directly measures observer disturbance within the
same FSDP job. The source manifest pins the probe and observer hashes.
Its injected state reader makes CPU regression possible. CPU tests exercise
nested deterministic and random modules, outputs, gradients, RNG preservation,
exceptions, and hook cleanup. They do not test CUDA, TE or MFSDP. No global
RNG reset or kernel monkeypatch is performed by the observer.

When resources are explicitly granted for a future diagnostic, first retain
all original inputs, seeds and thresholds. Attach the observer to the actual
FSDP root with pre-hook prepended, then selected named vision, language, decoder
layer, QSA indexer/dense core, MoE/router, and MTP modules. Use the rank-local
default CUDA `get_rng_state` as reader and store scope name, nested parent,
before/after hashes, counts and call order to local files. Take extra snapshots
immediately before and after `flash_next_forward_step` to cover code outside
the root module and FSDP boundary hooks. Collect resolved dropout, jitter and
force-routing flags, the concrete dense child class, and TE's actual backend
selection; fail closed if expected module paths or observer events are missing.
The existing one-time RoPE setup must be complete before each comparison.

Run an instrumented A/A first and require the unchanged numerical and routing
gates; only then compare GA4 and long-pack. Start at the outermost changed
scope and narrow to children: a parent RNG change also includes every nested
child and cannot by itself identify an operator. If a TE native call is the
first changed leaf, trace its selected backend and compare its dropout-zero
call in an isolated small fixture; a Python torch-dispatch trace alone cannot
see arbitrary internal C++/CUDA RNG use. A separate trace with identical
prewarmed and repeated forwards can distinguish one-time lazy setup from
per-forward state changes. Do not reset RNG inside scopes, change routing or
disable dropout to make the result pass. Record observer overhead and never
interpret this run as MFU or production 180B correctness.
