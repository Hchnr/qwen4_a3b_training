# QSA teacher rounding probe

The earlier 2K BF16 synthetic MFSDP A/B comparison failed the strict bitwise
gate: rank 0's third QSA sum changed, and rank 1's trunk layer 31 and MTP
indexer gradients changed. The sole candidate change computes teacher QK with
one shared K prefix and then gathers logits, instead of gathering K per query
and applying the original QK contraction. Different GEMM shapes/accumulation
can change floating-point rounding, but previous logs did not capture the
intermediate tensors; they do not prove the first divergent operation.

This test-only diagnostic repeats one baseline and one shared-teacher arm
with the same synthetic 2K/EP1-DP2 MFSDP tiny setup and takes detached CPU
snapshots of the initial-forward QSA inputs for rank 0 trunk layer 11 and rank
1 trunk layer 31 and MTP. The snapshot copies synchronize and may perturb
scheduling; neither timing nor equivalence to an uninstrumented run is assumed.
No real data or model is captured. Each snapshot is rank-local, SHA-bound and
the two arms' Q/K inputs, teacher tensors, shape and metadata must be bitwise
identical before a causal comparison is reported.

Offline replay uses captured inputs to reproduce original, shared and an
independent test-only pre-cast variant. It records A/A, B/B and P/P bitwise
repeats, loss and Q/K gradient differences, original-versus-shared logits,
masked valid logits and KL teacher targets per chunk. The first differing
valid dot product is compared with a direct FP64 product/sum on the same BF16
operands; this small reference is not a bound on downstream KL or gradients.
Where available, replayed baseline/shared QSA losses are compared bitwise with
the previously observed uninstrumented tiny runs. Any input mismatch,
nondeterministic repeat or mismatch against prior results limits attribution.

The pre-cast alternative is copied into the test harness only from the prior
`hcr/flash-next-qsa-teacher-precast-1230@bacabf0` work. It retains the original
gather and `einsum` contraction and moves BF16→FP32 casts before repeated
indexing. It trades memory and data movement for fewer repeated casts; it does
not eliminate gathered K, and it is not assumed faster. Do not enable it in
production or change either the previous strict gate or exploratory criteria.
Any performance test must be separately labeled and cannot count as MFU.
The offline tool's optional pre-cast microbenchmark runs only if strict
baseline/pre-cast equality, within-arm repeats and (when supplied) original
baseline-loss reproduction pass. It stages captured synthetic tensors on the
device, alternates the two paths after warmup, and reports synchronized wall
time, CUDA event span and allocator peak. It is neither whole-model timing nor
evidence that the previously failed shared-K gate passed.

## CPU synthetic check, 2026-12-30

With seed 99777, BF16 tensors, T=2048, segments 701/545/802, valid lengths
701/545/0, 8 Q heads, 2 KV heads, head width 32 and query chunk 64, the
single-thread CPU analysis examined 20 chunks. Baseline, shared and pre-cast
each repeated bitwise; their loss was 609.9677124023438 and their Q/K gradients were bitwise identical,
as were all valid teacher logits and targets. This was a newly generated
synthetic input on CPU, **not** the prior GPU tiny's captured tensors; it does
not reproduce or explain the GPU divergence, prove GPU correctness, or provide
performance data. The controlled GPU capture and replay remain pending while
the target devices are occupied.
