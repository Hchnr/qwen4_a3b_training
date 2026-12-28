# Four-lane multi-seed grouped vision diagnostic

This default-off experiment uses two independent uncaptured baselines and two
independent grouped-graph candidates. Every lane starts with the same real
BF16 checkpoint weights and rank-local RNG, and gets identical synthetic
activations and THD frame boundaries. The three-layer no-grad graph, native
reentrant checkpoint backward, FSDP2/GA4 and FP32-master/FP32-moment Adam
conditions remain as in `GROUPED_README.md`. It is not a VLM training run or
a performance benchmark.

For each update the four GA microbatches use four balanced lane permutations:
every lane appears once in every position and every pair precedes the other
twice. The seed controls the activations and rank-local RNG; RNG state is held
separately for each lane. Logs include baseline B vs A, each candidate vs A,
and candidate B vs candidate A, for every input/output/input-gradient,
parameter gradient, FP32 master, Adam moment and BF16 weight. Per-layer frame
perturbation, checkpoint/RNG checks, generation-invalidated stale handles and
per-rank peak allocated/reserved memory and allocation retries are recorded.
Group graph interior RNG states are not directly observable; candidate layer
RNG transitions are derived from the native dry run and explicitly restored.

`audit_multilane.py` checks the complete coordinate coverage and hard
invariants for both ranks. It does not assign a numerical tolerance, perform a
statistical test or establish equivalence. All outputs, including nonfinite
failures, must be retained. Per-parameter rows within a microbatch/step are
correlated; compare variation over seeds and repeats, not as independent rows.
The graph path has extra forward/dry-run work and can affect unobserved TE
state. Do not enable training or infer full-model or 27-layer behavior from it.

After independent GPU coordination, run one seed and a unique label at a
time. `run_multilane_once.sh` requires an immutable source tar and SHA256,
checks that its own contents match the tar, acquires the common node lock,
refuses an occupied node, uses H100 GPUs 0 and 1, times out after 1,800 s,
and writes its exit status, all logs, and rank JSONL to a fresh directory:

```bash
export QWEN_GROUP_ARCHIVE=/absolute/path/to/pinned-source.tar
export QWEN_GROUP_SHA256=the-archive-sha256
export QWEN_GROUP_NFS_CONTEXT='record any simultaneous shared-NFS work'
bash /absolute/path/to/matching/source/tools/vision_forward_graph_p0/run_multilane_once.sh 132 UNIQUE_LABEL
```

Suggested plan: seeds 132, 219, 701 and 2027, two separately labelled repeats
per seed. Stop after any failed hard invariant; retain the attempt and
investigate before continuing. The runner does not start an eight-run campaign
or authorize overlap with a throughput benchmark.

Resource budget: one otherwise idle eight-H100 node, two H100 ranks and its
exclusive benchmark lock. Four independent models plus eight live GA graph
pools per rank need more memory than the earlier three-lane probe. With
S=18,472, H=1,152 and BF16, the four explicit boundary-sized buffer classes
alone occupy about 3.81 GiB for the two candidates' three-layer/four-pool
setup; this is an inventory, not measured incremental peak, and excludes
models, optimizer states, graph-private workspaces and allocator fragmentation.
The actual diagnostic's synthetic frame layouts have fewer tokens; no memory
or runtime measurement is claimed until the GPU run. NFS reads of the three
checkpoint layers may contend with work on another node.

CPU tests validate the balanced schedule, record completeness, hard failures,
and a deterministic stochastic-layer simulation with GA4 and three AdamW
updates. They do not run a CUDA graph or Transformer Engine.
