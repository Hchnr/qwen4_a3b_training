# Stage-local frozen-row lookup research contract

This experiment is deliberately **not** imported by the training recipe. It only
implements CPU/Gloo lookup across an explicitly passed four-member owner group;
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
