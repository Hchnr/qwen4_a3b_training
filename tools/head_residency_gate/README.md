# GA4 output-head residency: CPU contract and real supervision fixture

The opt-in `torch_fsdp2_accumulate_output_layer` configuration retains the BF16 output head and delays its gradient reduce-scatter through GA4. With the masked head, backward-unshard skip, and single-parameter direct AllGather together, the 2-rank Gloo/small-model contract observed head AG/RS of 12/12 over 3 steps in the ordinary schedule and 3/3 with residency. These are operation counts, not GPU timings.

The first test used a uniform absolute tolerance of 0.003 and was too weak; its success is withdrawn as evidence of gradient/update equivalence. A stricter test records max absolute error, reference norm and relative L2 for each tensor, with a prespecified bound `error_l2 <= 0.015 * reference_l2 + 1e-8 * sqrt(numel)`. It includes weight change from the common initialization, rather than just the much larger weight, and compares a native repeat A/B before the candidate. Zero-gradient, missing-update and synthetic unsynchronized-contribution controls must fail the bound; the synthetic control is not an actual skipped-FSDP-collective test.

On master the three-lane CPU run `master-head-residency-cpu-ga4-three-lanes-1229c` **failed**: both ranks' native A/B comparisons passed, rank1 candidate passed, and rank0's third head weight change differed by relative L2 **3.1094%**, max absolute **0.0009765625**, beyond the stated bound. The CPU optimizer used BF16 parameters/states and is not the production optimizer. This is a concrete small-model counterexample, not proof that real GPU training necessarily fails. No gate pass or performance claim follows. Full log: `/tmp/qwen35-bf16-PXjBhe/master-head-residency-cpu-ga4-three-lanes-1229c.log` on master; commands used the same environment as `run_cpu.sh`. The gate is opt-in because its known failure must remain visible, not become a normal test-suite failure.

```bash
export BF16_PY=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
export PYTEST_DEPS=/share-mixed/project/eai_pwm/home/hcr/tmp/q35-vision-group-recompute-testdeps-1229
bash tools/head_residency_gate/run_cpu.sh <new-label>
```

`make_real_mask_fixture.py` reconstructs execution rank 0/1 and GA4 from all eight owner trace files, verifies 8×4 execution coordinates, sample and packed input/label/mask/pixel hashes, then stores actual label and mask tensors, trace SHA256, original owner paths and sample identities. Its independent owner-coordinate review was performed before generating `/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/head-residency-real-step5-r01-ga4.pt`, SHA256 `b8737e91c889e6e1f324ad61fd289688fd3bf1e5d07411b99ba2c5453b7d2515`. Supervision counts: rank0 5556/5556/5556/4543, rank1 5574/5574/5574/4543. Hidden activations are not included; they cannot be represented as real language outputs without a full-model capture. Source traces and training samples must be read again to regenerate; stage only when it cannot affect an active benchmark.

## Parameter-only resident prototype (experimental)

`retain_output_parameters_sync` is a default-off internal scheduling argument; it is not wired to a user training config. It keeps the head unsharded through the first three backward passes, while explicitly leaving gradient synchronization on for **every** microbatch. The last backward reshares parameters. Pinned FSDP2 `post_backward` reduces unsharded gradients independently of the reshard flag, but the code-path inspection alone is not a correctness proof.

The 2-rank Gloo BF16 small-model A/B/C GA4, 3-step test `master-head-param-only-cpu-ga4-1229a` observed head AG/RS **12/12 → 3/12**. Every microbatch checked the parameter and sharded-gradient state; among 264 candidate-to-baseline tensor comparisons, maximum absolute and relative L2 difference were both zero. Native A/B and the zero-gradient, missing-update and synthetic-unsynchronized negative controls passed. This is CPU only, tiny shapes and BF16 Adam, not the production optimizer; real-vocabulary GPU and full-model equivalence remain unproven.

```bash
bash tools/head_residency_gate/run_cpu.sh <new-label> param-only
```

Guarded prototype: the caller must attach both `guard.check_step` as optimizer pre-hook and `guard.finish_step` as post-hook. The guard rejects eval/no-grad, missing backward, incomplete GA4, zero or repeated step, omitted step, and failure between the optimizer hooks. It cannot stop callers bypassing or removing hooks, premature `zero_grad`, or in-place updates outside that optimizer. Hooks/reshard settings are not restored at scope exit; destroy and rebuild the model on scope exit or any exception. These are explicit **production blockers**; no training entry point is wired. The isolated gate checks the sharded head gradient after every microbatch, and a fourth lane zeroes the real accumulated shard on both ranks as a detector-sensitivity negative control.
