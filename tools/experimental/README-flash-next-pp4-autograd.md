# PP4 graph and loss research contract

This default-off CPU/Gloo experiment does not change the production PP1 guard.
Four processes each execute one toy stage on a fixed, padded 10-position input;
two packed microbatches make one optimizer update. It uses FP64 synthetic
parameters and inputs, no model checkpoints, no GPUs and no FP8. Each stage
sends its hidden state, the original graph-bearing multimodal embedding and a
13-element differentiable auxiliary-loss vector to the next stage. Reverse
messages carry gradients for all three. The final stage uses the embedding
shifted within each valid packed document for its MTP branch, and uses one
shared head for main and MTP losses. This is an explicit blocking-P2P,
serial-microbatch proof of the dependency, not a 1F1B schedule.

Only stage0 contributes update-wide denominators; PP ranks receive them by
broadcast rather than WORLD-summing replicated samples. The fixed test counts
are CE=10, MTP=9, each of the 12 trunk QSA query counts=5 and MTP QSA count=1.
The second microbatch has zero MTP QSA queries but still participates. The toy
QSA objective is differentiable KL with a detached teacher; it is not actual
QSA attention, MoE Top-10 routing, FSDP or a Qwen model. There is one pipeline
replica (DP1) and no expert parallel group; the real DP4 count reduction is not
covered.

Run from the repository root in an isolated environment:

```sh
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' timeout 45 torchrun --standalone --nnodes=1 --node-rank=0 --nproc-per-node=4 tools/experimental/flash_next_pp4_autograd_gloo.py --fault none
for fault in embedding kl denominator; do
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' timeout 45 torchrun --standalone --nnodes=1 --node-rank=0 --nproc-per-node=4 tools/experimental/flash_next_pp4_autograd_gloo.py --fault "$fault" || exit
done
```

The baseline A/A checks identical serial graphs before A/B. The candidate and
serial baseline then compare loss, each of 13 KL sums, all stage-owned
parameter gradients, nonzero image-input gradients, global gradient norm,
clipped AdamW parameters and its step/m/v state, using `rtol=atol=1e-12`.
The negative tests must detect a detached MTP embedding, a detached stage's KL,
and an inconsistent denominator; the latter must fail coordinated preflight
before any P2P. This script treats those intentionally injected failures as
successful negative contracts, not as successful training.

`tests/experimental/test_flash_next_pp4_semantics.py` additionally compares the
synthetic packed shift, query counts and normalized loss/gradient formula with
the pinned project's actual helpers. It requires those project's source files
at the SHA-256 values in the test; they come from snapshot `60db6a7`, not from
this research branch's unmodified base. One way to run it in this workspace:

```sh
PYTHONPATH=/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training/src:$PWD CUDA_VISIBLE_DEVICES='' python tests/experimental/test_flash_next_pp4_semantics.py
```

The project helper comparison passed with the pinned sources. WORLD4 baseline
and each of the three negative contracts exited 0 on all ranks. No attempt was
made to measure MFU. The test is not a production pipeline, full PLE/vision,
real router or true QSA training correctness proof, does not test rank failure
or checkpoint/restart, and cannot predict GPU memory, throughput or MFU.
