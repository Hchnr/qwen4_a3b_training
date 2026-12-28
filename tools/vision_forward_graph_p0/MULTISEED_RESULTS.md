# Four-lane grouped-vision diagnostic: seeds 132–135

Commit `ba5311e` ran four separately labelled worker experiments, seeds 132,
133, 134 and 135, one run each. Each used two H100 ranks, three real BF16
vision checkpoint layers in a single no-grad graph, actual THD frame lengths,
synthetic activations, FSDP2/GA4, and three GPU Adam updates with FP32 master
and moments. Two native baselines and two grouped candidates used balanced
execution orders. These are diagnostic runs, not performance benchmarks or
end-to-end VLM training; one run per seed is not a repeatability study.

All four processes and record audits exited 0. Per seed, 864 frame
perturbations across the four lanes preserved all other frames bitwise,
changed the perturbed frame, and matched the recorded RNG transition. The
controlled generation guard rejected each of eight old handles per rank/update
before and after optimizer updates, before CUDA launch. All required
checkpoint/RNG and lane-order records were present. Initial weights, inputs
and upstream gradients matched, and all 7,584 tensor comparisons per seed
were finite. Both ranks recorded peak allocated 4.969 GiB, reserved 6.684 GiB,
and zero allocator retries/OOM; this is a small synthetic-activation subgraph,
not full-model memory use. The candidate's per-layer forward RNG states are
derived from native dry-run snapshots and explicitly restored; intermediate
RNG inside the single graph and opaque TE state are not observed.

## Matched gradient comparisons

Columns are baseline B vs baseline A, candidate A vs baseline A, candidate B
vs baseline A, and candidate B vs candidate A. Each cell in the first table
is the maximum relative L2 across individual gradient tensors, ranks, updates
and microbatches. Maxima in a row can occur at different coordinates.

| Seed | Native B/A | Candidate A/native A | Candidate B/native A | Candidate B/A |
|---:|---:|---:|---:|---:|
| 132 | 1.277122% | 1.253747% | 1.290323% | 1.150832% |
| 133 | 1.084932% | 1.241255% | 1.380445% | 1.183463% |
| 134 | 1.155468% | 1.097955% | 1.272516% | 1.310400% |
| 135 | 1.348621% | 1.487903% | 1.098751% | 1.268200% |

Pooling squared error and reference norms over the 864 matched gradient
positions produces these size-weighted descriptive relative errors:

| Seed | Native B/A | Candidate A/native A | Candidate B/native A | Candidate B/A |
|---:|---:|---:|---:|---:|
| 132 | 0.412266% | 0.411837% | 0.412533% | 0.411550% |
| 133 | 0.408663% | 0.410749% | 0.411447% | 0.410644% |
| 134 | 0.412217% | 0.412783% | 0.412585% | 0.412499% |
| 135 | 0.410038% | 0.409709% | 0.410262% | 0.412087% |

This pooling weights large tensors and repeatedly counts correlated
accumulated gradients; it is not a test of statistical significance. Counting
positions where candidate A's error L2 is greater/less/equal to native B's
gives 393/367/104, 495/262/107, 425/342/97 and 416/340/108 respectively.
Candidate B's counts are 443/320/101, 504/255/105, 396/368/100 and
352/395/117. Positions share the same reference and are highly correlated;
the direction of counts cannot establish a systematic effect by itself.

The largest candidate relative error over the four runs is **1.487903%**,
seed 135, candidate A vs native A, rank 0, update index 1, microbatch index 1,
`layers.1.self_attention.linear_qkv.layer_norm_weight`. At that exact
coordinate native B/A is **1.348621%**, candidate B/native A **1.086734%**,
and candidate B/candidate A **0.961596%**; reference native-A gradient L2 is
1.744443 and maximum absolute differences vs native A are all 0.005859375.
Indices are zero-based; this is an unreduced resident gradient.

The largest *matched candidate-minus-native-B* difference is a different
coordinate: seed 133, candidate B, rank 0, update index 2, microbatch index 0,
the same layer-1 QKV layer-norm weight. Native B/A is **0.635858%**,
candidate A/native A **0.666515%**, candidate B/native A **1.380445%**,
and candidate B/A **1.056200%**. These observations show local candidate
deviations but do not by themselves establish or exclude a systematic
training difference.

The full rank JSONL and process/audit logs are retained under
`/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/grouped-multilane-worker-ba5311e-s{132,133,134,135}-r1/`.
The next larger-group, real-image or full-model numerical gates remain
unperformed. No production integration or throughput result follows from
these runs; the separate vision de-duplication investigation may inform which
path is worth testing next.
