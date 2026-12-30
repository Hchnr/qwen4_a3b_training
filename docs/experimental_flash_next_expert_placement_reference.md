# Static expert placement: CPU reference only

The module `qwen_sft.megatron.flash_next.expert_placement_reference` is an unwired CPU-only mathematical reference. It neither changes model construction nor enables a training option. It cannot load or save a native Megatron checkpoint, move actual EP/EDP parameter shards, or migrate a distributed optimizer. Its tensor methods intentionally reject non-CPU tensors.

`ExpertPlacement.logical_by_physical[p]` identifies the logical expert assigned to physical slot `p`. Each contiguous block of `experts / EP` physical slots belongs to one EP rank. The inverse is validated and used when reconstructing logical tensors. `PlacementBook` validates a complete ordered layer list, the owner count and per-owner size, and each exact permutation; its digest covers the canonical ordered mapping and topology, not the source dataset or the provenance of its inputs.

The reference computes logical top-k before mapping. It reorders both the full-width floating probabilities and the boolean routing map by `logical_by_physical` without detaching the probabilities, and applies the same mapping to full expert-indexed parameter, gradient and moment tensors. Only finite probabilities, exactly top-k non-dropped assignments and zeros outside the routing map are accepted. The module does not install the mapping at a Megatron routing hook or in a checkpoint loader.

The provided offline candidate for 48 trunk layers plus `mtp.0`, 512 experts, EP8 and 64 experts per rank validates to mapping SHA256 `cd7c9bee44b9fb4287f9ddd147fcf3282b0cf04ed340002c73c0670824302df3`. Its offline router counts include physical padded positions and are not measured speedup, training correctness, or evidence of generalization.

## Required integration work

- Megatron `BaseMoELayer` currently assigns a contiguous physical expert range per EP rank. `MoEAlltoAllTokenDispatcher` requires that contiguous range and partitions the full routing map by it. A candidate adapter would need to map the router's logical outputs *after* its top-k decision and before dispatcher preprocessing. Router metrics, auxiliary state and replay must retain logical IDs. Dense column reordering adds work and requires measurement. Compact-index/flex dispatch and unsupported routing variants must fail closed.
- Both FC1 and FC2 weights must follow the same per-layer placement. Initial import, native Megatron state keys, TE grouped-linear shard factories and `_extra_state`, expert-to-owner assignment, and both EDP replicas must remain consistent. Physical owner remapping cannot be implemented by editing only `local_expert_indices`.
- MFSDP wraps and shards parameter, gradient and optimizer storage. Any migration of an existing run must explicitly remap the actual shards of parameters, gradients, FP32 master weights, Adam moments, step counters, and associated metadata. A full logical-tensor reorder is not a distributed checkpoint conversion. Until an independently verified round trip exists, any experimental integration must explicitly prohibit checkpoint save/resume and cannot claim recoverability.
- Before any real-model run, test a small genuine Megatron MFSDP/EP model with A/A baselines and a nontrivial placement B: logical top-k and expert outputs, loss, input/router/expert gradients, EDP consistency, weight and Adam moment updates over multiple steps. Cover each of 48 trunk layers and MTP mapping, and bound BF16 changes against measured A/A noise. Checkpoint and optimizer save/load round trips are separate requirements before enabling them. Measure actual step time, communication and effective MFU; offline load ratios are not throughput.

## CPU contract

Run `PYTHONPATH=src python -m unittest discover -s tests/unit -p test_flash_next_expert_placement_reference.py -v`. Seven tests cover malformed layouts, layer order, balanced owners, inverse mapping, dense Top-10 routing checks, a tie counterexample, and synthetic float64 A/A/B output, gradients and Adam updates. An additional full in-memory Adam-state reorder checks a third update. This does not exercise BF16, distributed collectives, real MFSDP/TE storage, production checkpoints or 180B throughput.

## Local WORLD4 Gloo contract

`CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:. python tests/contract/owner_placement_gloo_runner.py`
runs four local CPU ranks with 16 synthetic experts and real variable-size,
autograd-aware Gloo all-to-all dispatch and return. The test computes logical
Top-10 first, maps both assignments and probabilities to contiguous physical
owners, and restores logical expert order for comparison. It uses a full,
independently evaluated logical reference on every rank and a fixed float64
`rtol=atol=1e-10` threshold; no tolerance is selected after the result.

Three input scenarios cover unequal token counts and an empty source rank,
tied Top-10 logits with an owner that receives no assignments in either
placement, and a globally empty input. Each scenario performs two optimizer
updates for contiguous A, repeated A, and permuted B. A/A route, output,
input and router gradients, all logical expert gradients and weights, and
AdamW first/second moments are required to match exactly; A/B and each arm
against the logical reference must meet the fixed tolerance. Router gradients
are summed across the four replicated ranks before the optimizer update.
The globally empty case tests collective and zero-gradient behavior only;
it is not a valid real training step.

The runner separately injects a rank-2 exception while peers participate in a
collective, and requires a nonzero launcher exit and `ECHILD` after local
process-tree cleanup. On 2026-12-30 both a normal run and the injected-failure
run met these conditions in the control container; the original seven CPU
reference tests also passed. This is not a real Megatron dispatcher, NCCL,
BF16, GPU, MFSDP, EDP replication, TE extra-state, distributed checkpoint,
actual model output, performance, or MFU result.

## Prepared BF16/NCCL research contract (not yet run)

`tests/contract/owner_placement_nccl_runner.py` runs the same synthetic WORLD4
route and actual variable-size bidirectional autograd-aware all-to-all on one
node. The GPU version uses BF16 expert GEMMs with FP32 router, master weights,
gradients and AdamW moments; casts are part of the synthetic graph. This does
not reproduce BF16 parameter storage, grouped GEMM, TE, Megatron, FSDP or EDP.
It computes logical Top-10 before mapping and checks each local owner against
an independent complete logical reference, then checks all logical expert
gradients and two optimizer updates. Varied token counts, an empty source,
an empty owner, globally empty data and tied router scores are covered.

A/A repeats must be bitwise identical. A/B and each arm against reference
must satisfy the **predeclared** elementwise `rtol=0.02, atol=0.003` and
relative L2 at most `0.01`, with non-finite values rejected. The runner records
aggregate observed differences, uses deterministic CUDA algorithms with TF32
disabled, and must fail rather than loosen these bounds. This tolerance is an
experimental gate, not a production numerical acceptance limit. Rank-2 failure
must produce a nonzero launcher exit, the injected-failure marker and ECHILD;
the outer guard must neither time out nor force a cleanup signal. No claims of
performance or MFU are possible from this synchronizing test.

The research runner requires the explicit `--backend nccl --devices 0,1,2,3`
form with four distinct local physical indices, holds selective, expert-retain,
flash-next, offset, overlap-world4 and qsa per-device locks and applicable
flash-next/qsa pair locks through ECHILD, and checks those GPUs for no active compute
applications and at most 16 MiB of residual memory after acquiring locks.
It does not preempt other tasks. If cleanup fails to reach ECHILD, it retains
locks until ECHILD; as with any process, SIGKILL of the runner itself and a
permanently uninterruptible child cannot be made safe by Python alone. GPU
ownership in other lock namespaces and simultaneous non-cooperating jobs must
also be checked by the operator. Do not run while a 16-card job is active.
The runner discards inherited `NCCL_*` and `TORCH_NCCL_*` settings and pins
`NCCL_DEBUG=WARN`, `TORCH_NCCL_BLOCKING_WAIT=0`,
`TORCH_NCCL_DUMP_ON_TIMEOUT=0`, and `TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC=2000`
for this test only; the process-group timeout remains 15 seconds. These values
are not a proposed production configuration and do not ensure a dump is saved.

Control-container validation only:

```
python tests/contract/owner_placement_nccl_runner.py --backend gloo
python -m unittest discover -s tests/unit -p test_owner_placement_nccl_runner.py -v
```

The Gloo mode executes the same protocol using CPU float64, with GPUs hidden,
and has been run for normal and injected-failure modes. The first NCCL/BF16
attempt failed as described below; the selected numeric thresholds and CUDA
zero-split cases have not passed a complete GPU contract.

### NCCL a03 result and independent revised reference

The first WORLD4 NCCL/BF16 attempt on 2026-12-30 **failed** its predeclared
contract. The original contiguous A layout failed before a B comparison: one
of 560 FC2-gradient elements differed from the complete logical reference by
0.009765625 (relative 0.0520833), exceeding the original rtol 0.02/atol 0.003
test. Its normal arm returned 1 and ECHILD. In the separate failure-injection
arm, the initial NCCL barrier did not finish, no injection marker appeared,
and the outer 180-second guard timed out (exit 124) and achieved ECHILD. That
arm is a failure, not evidence of correct fault propagation. The four GPUs and
all 28 device/pair locks were checked released. The source and raw logs are
archived at shared tmp `flash-owner-nccl-a03-evidence-1230.tar.gz`, SHA256
`cab80784c15e7bcf58923b1e1b7b9a26810471506c329523558d5d139b5550f1`.

Audit identified an important difference in reference computation: a03's
independent reference performed a full BF16 einsum separately for each source,
including unselected experts, and then accumulated source gradients. The owner
path first combines selected rows across sources and performs one per-expert
GEMM. These shapes and BF16 accumulation orders differ, so the A failure alone
cannot establish an owner-placement error or its precise cause. The revised
reference concatenates inputs in source/token order and uses selected rows for
each logical expert; it still independently computes logical routing and
parameters. It does not establish equality by construction, and A/A must still
be checked before A/B. A new GPU attempt is an independent experiment; a03's
failure and original gate remain unchanged. For diagnosis the revised worker
also binds NCCL's device explicitly and logs each rank's visible device/current
device and init/barrier stages. a03's source requested local-rank device binding
but its logs did not record actual per-rank binding, so it cannot prove that
binding was or was not responsible for the barrier hang. The revised protocol
has been checked only on CPU/Gloo; no revised NCCL outcome is claimed here.

### Isolated fault observation contract

The independently opt-in `--fault-observe` mode runs **only** the rank-2 fault
arm. It writes per-rank phase markers to 0600 files in a 0700 node-local output
directory; each contains rank, phase, monotonic and wall times, and exception
type only, never tensor contents, environment or arguments. Markers cover
initialization, barrier, immediately before rank-2's injected raise, nonfaulting
rank all-reduce before/after, exception, and process-group destroy before/after.
The launcher separately records its launch and actual ECHILD/timeout result.

Before this GPU experiment, success is fixed as: all four rank records show
barrier completion; rank2 shows ordered injected raise, exception, before and
after destroy; launcher logs the injected failure, exits nonzero without the
outer 180-second timeout/health/interruption, and all descendants reach
ECHILD. Missing or malformed records, failure to reach injection, timeouts or
an outer-guard forced stop are FAIL. torchrun may terminate peer ranks after
the injected rank exits. SIGABRT of rank 2 before it can emit the
required markers is therefore FAIL even if the overall launcher does terminate.
The observation is not a complete numeric contract or production recovery
proof, and logging changes scheduling. Default mode leaves per-rank fault
observation disabled. On CPU/Gloo the fault-only observation and the normal
two-arm protocol both passed. The GPU/NCCL c01 fault-only observation failed:
all four ranks recorded `before_destroy`, none recorded `after_destroy`, and
the 180-second outer guard timed out; ECHILD was reached only after termination.

### Isolated fail-fast fault experiment (pre-registered)

After the recorded c01 failure, a **test-only**, explicit
`--fault-observe --fault-fail-fast` option skips the Python-level synchronous
`destroy_process_group()` in a rank that raises, records
`skip_destroy_on_error`, and immediately rethrows the original error to
torchrun. The default and the full numerical contract retain the previous
behavior. This does not change or demonstrate the correct failure path of a
real training launcher, nor does it guarantee interpreter/NCCL cleanup. The
four-rank experiment remains no-save, synthetic and non-performance.

Its pass criteria are fixed before running: all ranks record barrier return;
rank2 records `before_injected_raise`, `exception` and
`skip_destroy_on_error` in that order, without either destroy marker; torchrun
emits `INJECTED_RANK_2_FAILURE` and exits nonzero; the outer guard does not time
out, receive an external interruption or trigger a health stop; all children
reach ECHILD. Missing phase markers, SIGKILL of the guard, missing injected
marker, or outer timeout remain FAIL. torchrun may terminate other ranks.
This experiment has not run on NCCL; it cannot retroactively change a03, b01,
or c01, and no NCCL recovery or production correctness is inferred.

### Unwired pre-FSDP tiny adapter prototype

`tools/experimental/flash_next_static_owner_tiny.py` is **not imported by the
training code**. It is restricted to a fresh no-save WORLD4/EP2/EDP2 tiny with
16 experts and 48 trunk layers plus one MTP layer. All WORLD ranks preflight
the exact mapping, Cartesian EP/EDP group membership and expert shapes before
any model mutation; Parameter aliases and unsupported dispatch/configuration
are rejected. Before mutating any weights it compares each expert parameter
with its EDP replica. It then gathers tiny unsharded FC1/FC2 parameters over
each EP group, copies the mapped logical expert into each physical slot while
preserving the Parameter object, verifies the copy and EDP replicas, and
requires WORLD success. These explicit synchronizations are correctness
instrumentation, **not** a throughput implementation.

After weights are placed, the exact native all-to-all dispatcher input is
wrapped to remap both dense logical Top-10 mask and probabilities; the router
itself and its logical-ID metrics remain untouched. The immutable mapping is
precreated on the parameter device. The prototype rejects graph/partial MoE,
flex, megakernel, unsupported precision, capacity/drop/padding and changed
dispatcher settings. It does not restore arbitrary mutated model state if a
collective or process fails after movement: the entire ephemeral model must be
discarded. EDP verification cannot repair a prior inconsistency.

An active `TinyNoCheckpointScope` must patch the supplied, pinned Megatron
training/checkpointing, torch DCP and dist-checkpointing save/load entry points
and completion callback; dispatch rejects use after the scope exits or a target
is altered. This does not prevent arbitrary direct filesystem writes or unlisted
save APIs. A real tiny harness must instantiate the actual modules, audit the
reachable save/resume paths, start fresh before any optimizer exists, keep the
scope active through the run, and never treat the diagnostic output as a
checkpoint. The prototype has no optimizer/gradient state migration or TE
extra-state/checkpoint mapping.

The fake-module CPU `owner_placement_tiny_adapter_runner.py` contract covers
the full 49 layer identities and 784 local BF16 expert Parameter objects in a
WORLD4/EP2/EDP2 Gloo topology, including value placement, identity preservation
and remapped probability gradients. Six additional arms require WORLD rejection
before mutation for no-save false, missing guard, inconsistent mapping, aliased
parameters, unsupported dispatcher and unequal EDP replicas; a rank2 fault is
reaped separately. The checkpoint guard is exercised against mock modules.
This is not a real Megatron dispatcher, actual TE/MFSDP, GPU/NCCL, optimizer
update, checkpoint, training speed or MFU validation.
