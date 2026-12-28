# Three-layer single-graph gradient differences and next diagnostic

Experiment `master-vision-group-b65ed70-1229a` used commit `b65ed70`, two
H100 ranks, one graph spanning three vision layers, FSDP2/GA4, three FP32
master/FP32-moment Adam updates, real THD boundaries and synthetic activations.
Two uncaptured baselines and the graph candidate started from identical BF16
parameters and received identical inputs/upstream gradients. Master could share
NFS with the worker compile; this is not a performance result. Raw data:

`/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/master-vision-group-b65ed70-1229a/metrics/`

## Matched comparisons

The candidate's maximum per-tensor gradient relative L2, **1.722298%**, is
rank 1, update index 2 (third update), microbatch index 2 (third microbatch),
`layers.1.self_attention.linear_qkv.layer_norm_weight`, shape `[1152]`.
This is the resident, unreduced accumulated gradient. Comparing the same
rank/update/microbatch/tensor against the same baseline A gives:

| Statistic | Baseline B vs A | Candidate vs A |
|---|---:|---:|
| reference gradient L2 | 2.347791 | 2.347791 |
| error L2 | 0.026599 | 0.040436 |
| relative L2 | 1.132929% | 1.722298% |
| max absolute error | 0.0078125 | 0.01171875 |

The independently observed baseline maximum of 1.407241% is a different
tensor/step: rank 1, update index 1, microbatch index 0,
`layers.0.mlp.linear_fc1.layer_norm_weight`; its matched candidate error is
1.212161%. At the first tensor above, rank 1's third-update microbatches 0,
1 and 2 have baseline/candidate relative L2 of 0.839516%/0.992254%,
0.967282%/1.395598% and 1.132929%/1.722298%. At final reduced-shard
microbatch 3 they are 0.794956%/0.734347%; unreduced and reduced values
represent different tensors and should not be treated as repeated samples.

Across all **864** matched rank/update/microbatch/parameter gradient records,
candidate error L2 is greater in 382, smaller in 375, and equal in 107 (of
which 96 have zero error in both). Pooling squared error and reference norms
over the records gives 0.412269% baseline and 0.411850% candidate. This is a
size-weighted descriptive statistic: the accumulated microbatch gradients are
correlated, large tensors dominate it, and it is not a significance test.
This one run does not show a consistent global expansion, but does show a
larger candidate deviation at the named position; it cannot exclude a
systematic layer-specific or seed-dependent problem. The historical 1.5%
threshold from a different gate must not be silently transplanted to, or
relaxed for, this measurement.

648 per-layer frame perturbations had all other frames bitwise unchanged;
all reference/graph outputs and gradients in the 3,792 tensor-comparison
records were finite. Group replay's overall RNG state matched the native
three-layer dry run, but per-layer forward RNG states inside the graph were
**not directly observed**: they were taken from the dry run and restored at
the native checkpoint boundaries. Extra dry runs/replays may alter opaque TE
state. This evidence establishes neither training equivalence nor safety of
arbitrary graph-pool reuse.

## Proposed next gates; do not start without GPU coordination

1. First harden a separate diagnostic revision with controlled lane-order
   permutations and at least two native and two candidate lanes per run; use
   equal initial state, input fingerprints, RNG and optimizer settings.
   Record both native-vs-native and candidate-vs-candidate variability as
   well as both against a common native reference. Preserve every per-rank,
   per-step, per-microbatch and per-parameter metric and compare the same
   positions above. Do not change numerical tolerances or enable training.
2. Repeat independent seeds, for example 132, 219, 701 and 2027, twice per
   seed, on the same node with its benchmark lock, using real FSDP2/GA4 and
   three or more FP32-master/FP32-moment updates. Rotate execution order so
   candidate placement cannot be confused with order effects. Seeds/replicates,
   not the correlated gradient rows, are the independent units of comparison;
   report all trajectories including failures. RNG traces, checkpoint restore,
   THD frame perturbation and stale-handle negative checks remain mandatory.
   This needs one otherwise idle H100 node with at least two GPUs; the current
   runner has a per-attempt 1,800-second timeout. Measure actual diagnostic
   wall time and memory rather than assuming the old run generalizes. Shared
   NFS reads of checkpoint shards may contend with other node benchmarks.
3. After the multi-seed three-layer evidence, implement and validate larger
   contiguous groups in stages (e.g. 6, 9, then 27), with fresh numerical
   A/B, actual frame layouts, four independent GA graph-pool lifetimes and a
   bounded cache. The current implementation hard-codes three layers; no
   larger group is implemented or validated. Do not extrapolate its speed.
   Audit input fingerprints and include real image-derived activations before
   any full-VLM consideration; full-model loss, gradients and FP32 optimizer
   state require their own 8-rank comparison and longer-run validation.

Memory must be gated before any scaling experiment. In an older rank-0 trace,
visual patch length is 17,520–18,480 and hidden size 1,152. At S=18,472,
one BF16 boundary activation occupies 0.039637 GiB. The current diagnostic
holds four explicit per-layer boundary-sized classes per graph (outputs,
native dry-run references, before-input and after-input checks). Four GA pools
therefore occupy about 1.90 GiB for three layers or 17.12 GiB for 27 layers
for those buffers alone, before graph-private workspaces, activations, RoPE,
parameters, alignment and fragmentation. These are buffer inventories, not
measured incremental training peaks: native checkpoint storage may overlap or
be replaced. The previous full recipe's reported allocated/reserved peaks were
70.650/75.795 GiB, making naive 27-layer four-pool capture incompatible with
the apparent headroom. Measure per-rank allocated, reserved, graph-pool and
allocator retries, set an explicit cap, and stop/fall back before live pools
are evicted; do not weaken lifetime checks to fit.
