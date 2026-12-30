# Native long-pack RNG localization, 2026-12-30

The archived WORLD2 `23293ac` A/A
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

The first actual scoped WORLD2 attempt (`e625c1f`) passed two A/A updates with
the observer on only one side. In all four rank/update reports and all four
microbatches, the changed leaf scopes formed a continuous RNG-hash chain of
exactly 15 `TEDotProductAttention` calls: two vision, 12 trunk QSA dense,
one MTP QSA dense. The A/B then failed on the same CUDA RNG and A_log gates as
before. A TE module scope includes its hooks and possible inner functions; it
does not identify the backend or native operator. Complete results are saved
in `/share-mixed/project/eai_pwm/home/hcr/tmp/flash-native-pack-evidence-e625c1f-1230.tar.gz`
(SHA256 `437a24f88166e7fe06f5a24ed3ecb6c10dceb85e721f0af460f84bab8f844ad6`).

`flash_rng_scope_observer.py` is an **opt-in** read-only module-hook
prototype, not installed in the production recipe. The tiny guarded pair may
enable it with `--rng-scope 1`. Its A/A reference has no observer and its A/A
candidate has the observer, both using identical original batches. The gate
requires the unmodified RNG/route/buffer/numeric tests plus complete observer
scope coverage; only a clean independent audit permits A/B, where both paths
have observers. Thus A/A directly measures observer disturbance within the
same FSDP job. The source manifest pins the probe and observer hashes.
The subsequent revision additionally hooks TE's actual Flash/Fused/Unfused
child calls and records invocation order, dropout, training mode, Q/K/V shapes
and packed offsets without tensor contents. It pins the relevant Python source
hashes from the training venv and Megatron. Its TE native binaries are not
hash-pinned by this check. The added hooks have passed CPU mock tests only and
must themselves pass the same two-update GPU A/A control before interpreting
their backend observations.

The first attempt to collect those extra backend hooks (`860c7fe`) was stopped
by the GPU guard during A/A initialization when the two NVML compute PIDs
changed and their namespace ownership could not be established. Both owned
ranks received TERM, the owned child tree was cleared, and A/B did not start.
No backend metadata was produced, and the process identity anomaly must not be
assumed harmless. The source and failure evidence are archived at
`/share-mixed/project/eai_pwm/home/hcr/tmp/flash-native-pack-evidence-860c7fe-1230.tar.gz`
(SHA256 `773f5cbcde42acf17690f77d9dd77ac67da20f00d3b2855721a6200ea80c02c6`).
`flash_te_rng_repro_input.py` is CPU-only preparation for a later isolated
zero-dropout fixture: it requires an actually observed backend, exact BF16 QKV
shapes, mask and complete THD offsets; it cannot infer data missing from the
failed attempt.

After a fresh resource check and explicit coordination, a single subsequent
`860c7fe` attempt passed two instrumented-versus-uninstrumented A/A updates.
The first A/B update retained the earlier CUDA RNG and A_log failures. In all
15 calls per forward the actual invoked child was TE `FusedAttention`, in
training mode with dropout 0. GA4 made two vision calls per forward with
BF16 Q/K/V `[8,4,16]`, and 13 QSA-dense calls with Q `[96,8,32]`, K/V
`[96,2,32]`; packed made two vision calls `[32,4,16]` and 13 calls with Q
`[384,8,32]`, K/V `[384,2,32]`. The default CUDA RNG hash changed within
every one of these child scopes. It remains possible for a child hook or its
native implementation to account for the change; this is not an isolated
proof or a claim about full-size sparse QSA.

The corresponding two-rank data and source archive is
`/share-mixed/project/eai_pwm/home/hcr/tmp/flash-native-pack-evidence-860c7fe-0610b.tar.gz`
(SHA256 `8cbb293407d4282676c20ddee8cba47283b1c0f22733c07a64f89328bc8f734c`).
`flash_te_rng_minimal.py` is a **prepared, GPU-untested** single-rank fixture
using synthetic zero Q/K/V and geometry extracted from one observed scope.
It invokes actual Megatron `TEDotProductAttention` twice with zero attention
dropout, requires the same observed backend, records default CUDA RNG before
and after each call, and does not restore RNG between calls. It needs a new,
independently verified one-GPU process/resource guard and fresh resource
admission. The opt-in environment variable in the script is not a guard, and
the fixture has not been run or shown to select the expected backend.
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

## Preserving call order while reducing materialization

For both ranks, the first short microbatch and the long packed input invoked
the same 15 FusedAttention modules in the same order, and every corresponding
module's before/after CUDA RNG hashes matched. The four-short path invoked
60 such calls per update; one long forward invoked 15. This is an observation
for the tiny shapes and captured tracker, not a general Philox increment rule.
Calling unrelated random ops or resetting/seeking the generator to force the
final hash would change how intervening or future stochastic operations see
randomness and would not resolve the independently observed GDN gradients.

`flash_rng_schedule_proxy.py` is a CPU counterexample and validation sketch.
Its fake zero-dropout attention deliberately advances a CPU generator; it is
not TE or a model of exact CUDA random offsets. Under fixed synthetic inputs:

* Processing the original microbatches in original order while simulating one
  retained parameter materialization preserves outputs, gradients, event order,
  final RNG and the next stochastic draw. The 4→1 gather count is a simulated
  callback, not a real FSDP or NCCL result.
* One concatenated fake attention call can preserve the toy's outputs and
  gradient while changing the final RNG and the next caller's random value.
* Reordering calls across layers can keep the same number of random calls and
  final RNG but assign different random values to an intervening stochastic
  operation, changing outputs. A matching final hash alone is insufficient.
* A real CPU FP32 AdamW first step, using the previously recorded clipped
  A_log gradient elements and unchanged lr=0.001/eps=1e-8, reproduces the
  approximately 0.000886 and 0.001792 master differences. This does not explain
  which BF16/GDN operation introduced the original gradient difference.

The viable next experiment is bounded **parameter residency with the original
microbatch/forward/backward order**, not a scheduler that compensates RNG or
accepts the failed long-pack comparison. The separate one-expert-unit MFSDP v2
prototype documents its private lifecycle, native event/binding checks and
earlier separate WORLD2/4 observations. It must first pass its own same-source
observer A/A and hold A/B with the real vision, 13 QSA KL, MTP, Top-10,
gradient/Adam, CUDA RNG and TE module coverage. Hooks, reduce-scatter order,
prefetch, CUDA storage lifetime and rank-failure cleanup remain unproven for
production EP8/EDP2. Its estimated 600 MiB full BF16 buffer and hypothetical
8→1 EDP2 gathers for one unit are capacity/traffic calculations, not a speed
result. One unit alone has no demonstrated path to the MFU goal; scale only
after measuring actual rank-level peaks, retries, collectives and wall time.
