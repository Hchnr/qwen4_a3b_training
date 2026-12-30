# Stage-local frozen-row lookup research contract

This experiment is deliberately **not** imported by the training recipe. It only
implements CPU/Gloo or CUDA/NCCL lookup across an explicitly passed owner group;
it does not create PP stages, preserve the production GPU/NCCL path, load model
weights, save checkpoints, or implement distributed failure recovery. Existing
PP=1 guards remain in place. The group must contain precisely the PLE-owning
stage ranks, created in a globally consistent order, and every member must call
this routine in the same order, including empty requests. A collective failure
after preflight requires aborting the group. No assumptions are made about
recovery from a lost process.

Rows are held once in equal consecutive BF16 CPU shards. Each rank sends only
requested global row IDs to their owners and receives the selected rows back in
original order; repeated requests are not deduplicated. The synthetic test alone
constructs a full reference table; the lookup routine itself does not construct
or broadcast one. It uses frozen rows and does not create table gradients.

Run the synthetic test in an isolated worktree with PyTorch CPU/Gloo available:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 timeout 60 torchrun --standalone --nproc-per-node=4 tools/experimental/flash_next_frozen_lookup_gloo_contract.py
```

The WORLD4 test uses a new group (not WORLD), comparing both the existing
project `trainable_lookup` and dense reference with the candidate on BF16 data,
consumer gradients and unchanged rows. It exercises all owners and boundary
IDs, duplicates, empty requests, an all-empty group, one-owner hotspots and
2-D IDs. One-rank injected errors (negative/out-of-range IDs, wrong ID dtype,
unequal owner geometry, trainable weight and noncontiguous ID) cause all four
ranks to reject before request exchange; the group is used again after each
rejection. The result only covers synthetic CPU requests and a simple trainable
consumer, not an actual PLE module, GPU kernel, 16-rank pipeline, full model or
end-to-end checkpoint/optimizer semantics.

For the actual frozen BF16 table with 51,200,245,760 elements, changing equal
ownership from WORLD16 to one stage of four owners changes per-owner CPU table
storage from about 5.96 GiB to 23.84 GiB, holding total storage fixed. If all
stage-0 owners are on one node, that node gains 47.68 GiB of table storage and
the other node loses it. Additional ID/response buffers, communication,
allocator overhead and unequal other model state are not included. This is a
capacity calculation, not an observed memory peak or speed measurement.

## Pre-registered CUDA/NCCL synthetic contract

Before any CUDA run, compare against the actual project's frozen CPU owner
(`FrozenHostEngramOwner`) and `trainable_lookup` at the two source SHA-256
values hard-coded in `flash_next_frozen_lookup_device_contract.py`. The older
WORLD4 contract above compared `trainable_lookup` with its ordinary CPU tensor
embedding branch; it did not cover `FrozenHostEngramOwner`.

The new test uses a node-local copy of those exact two source files and its own
research scripts, 4 ranks on 4 GPUs, one explicit NCCL group, CPU BF16 owner
rows, CUDA request IDs/returned rows and a BF16 trainable consumer. A/A of the
existing path precedes A/B for every case. **Pre-registered pass:** on every
rank the reference A/A and candidate A/B outputs and consumer parameter
gradients must be bitwise equal, the frozen owner table must be unchanged, all
six one-rank validation faults must be rejected by all four ranks and each
subsequent valid lookup must succeed; all four ranks and launcher must exit 0,
and all descendants be reaped. Empty batches, the all-empty case, owner
boundaries, duplicates, hotspots and 2-D IDs are mandatory. Any exception,
missing rank, timeout or inability to prove cleanup is failure/incomplete; no
numerical tolerance is relaxed after observing results.

Before launch require both nodes free of GPU compute processes and any 16-GPU
run, check all known cooperating locks on both nodes, atomically acquire and
hold all locks relevant to the four selected devices, then recheck target GPU
UUID, used memory, utilization and compute processes. Run once from a
hash-verified node-local bundle; hold locks until the exact process subtree has
exited and reaped. Recheck GPUs and record actual launcher status. A CPU/Gloo
contract alone does not establish CUDA/NCCL behavior. This synthetic consumer
is not the actual PLE projection, and neither test establishes 16-rank PP,
training correctness, checkpoint recovery, throughput or MFU.

The first GPU attempt at `e655471` was INCOMPLETE: its launcher inherited
`WORLD_SIZE=2`, and torchrun resolved the unspecified `--nnodes` to 2, waiting
for a second node; no rank result was produced. After 100 s the guard stopped
its own launcher, reported ECHILD and all eight local GPUs empty. A CPU-only
reproduction and parser inspection confirmed this configuration cause.

The revised guard fixes node count and node rank explicitly to 1 and 0 and
removes only inherited distributed-rank/rendezvous variables; other environment
entries survive. CPU tests exercise local WORLD4 with a polluted distributed
environment, lock conflict before launch, keeping locks until adopted children
are reaped, and a guard signal terminating only its own process group. The
fixed four-GPU contract remains separately subject to all pre-registered
checks and has not been passed merely by these CPU tests.


On the authorized rerun with `999a03e`, the fixed four-GPU NCCL contract
passed on all four ranks with exit 0 and ECHILD; all local GPUs returned to
0 MiB/0%. The source bundle, raw rank log and recorded status are archived at
`/share-mixed/project/eai_pwm/home/hcr/tmp/flash-pp4-nccl-evidence-999a03e/`.
The first timeout remains separately archived as INCOMPLETE. This is still only
a synthetic host-row lookup and consumer test; it is not a full PLE or PP4
training test and provides no MFU measurement.
