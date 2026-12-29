# 4K packed QSA shortcut diagnostic gate

This is an opt-in, local/no-save 16-H100 diagnostic. It does not claim a
production-ready model, recovery, throughput, MFU improvement, or a 180B
gradient audit. The benchmark keeps BF16, 4K physical length, GA1/GBS16,
all inputs and supervision, real Top-10 MoE routing, trainable QSA indexers,
MTP, and native 64-row chunked CE. The only selected recipe change is
`train.qsa_packed_shortcut=false -> true`.

For any physical document (including padding) with `length // 4 <= 512`, all
completed causal blocks fit the 2048-token selection budget. The shortcut skips
the native indexer's **hard block-selection forward**, whose bit selection is
detached from the loss. The separate project KL still calls the same indexer's
Q/K projection, query norm and key norm with gradients in each of the 12 main
layers and the MTP layer. This does not replace or approximate a selected block
or MoE route. Long inputs are not supported by this diagnostic: they abort the
entire WORLD group at the existing update-staging all-reduce, before model
forward, rather than allowing per-rank FSDP execution to diverge. Runtime
offset proof failures also fail closed. The regular setting defaults to false.

The config and launcher bind this path to a 60-step local no-checkpoint run,
TP1, native QSA ratio 4/budget 2048, and CE chunk64. Exact resolved settings,
model/data identity and the flag are included in the existing cross-rank
snapshot. The 60-step input gate checks the original and shortcut WORLD16 CPU
audits against pinned per-node manifests, all 16 rank records and all 60
updates, exact batch content/geometry/loss denominators, and every physical
segment against the threshold. This is a data/eligibility check only. The
actual runtime must still show 16 ranks x 13 layers hitting
`_DenseQSASelection`, with the original selected geometry and dense core.

In the existing fixed-source baseline audit, 960/960 packs met the physical
threshold, maximum segment 1459. This is a small repeated dataset and does not
establish eligibility for other data. Tensor version and identity checks do
not detect writes through `.data` or raw pointers; the diagnostic assumes the
project-owned offsets are not modified that way.

## Completed tests

- Pinned Megatron CPU contracts: 23 passed for main/MTP QSA and KL gradients,
  native vs shortcut, physical padding, threshold/fail-closed behavior and
  staging. With just one visible block, KL and its gradient are mathematically
  zero; tests also include positive multi-block KL gradient cases.
- Two-rank Gloo staging: both ranks pass valid inputs; either rank's oversized
  physical padding segment causes both ranks to abort before forward. The
  original `--standalone` rendezvous timed out; an explicit loopback static
  rendezvous was used for the passing run. This is WORLD2, not WORLD16.
- Master GPU0/1, two-rank NCCL and pinned Megatron FSDP v2: normal and
  checkpoint-replay cases both passed on both ranks. The toy model uses the
  real project QSA attention/loss and native hard selector, with a small dense
  causal core instead of the production TE core. Main and MTP output, KL,
  input gradient and all FSDP shard gradients had max absolute difference 0
  in these tests; WORLD nonzero gradients were observed for each main/MTP
  indexer projection and Q/K norm. Baseline hard-selection calls were `[1,1]`
  normal / `[2,2]` replay; shortcut calls were `[0,0]` in both. Raw logs and
  per-rank outputs are in `/tmp/flash-qsa-shortcut-fsdp-1230-result.tar`,
  SHA256 `c9587fe4b1745d33eeeec3b099397e6e0af113761b1b095a559124fb893c2c06`.
  This synthetic test does not cover EP8/EDP2 or the full model.
- The manifest/source and 60-step comparison gates pass synthetic tests and
  reject mutated source/data, missing files and ineligible geometry.
- The independently rerun shortcut-data audit completed on both nodes with
  exit 0. The strict data gate passed independently on both nodes for all
  16 ranks x 60 updates: pack identities, masks, labels, image hashes,
  geometry and loss denominators exactly matched the baseline 60-step audit;
  all 960 physical segment sets were eligible (maximum segment 1459). The
  cross-node evidence archives on the controller are
  `/tmp/flash-shortcut-proof-s1-node0.tar` and `node1.tar`, SHA256 respectively
  `891ad623a483612bf3fa943a3e8277037ba02547d8ef964a9e607db4f00ca4ba`
  and `097c2083d4ddf5004e6a22b4a2a6f7ae0627f26af6b092b89f05a73ba1d28848`.
  This covers this fixed dataset only; it is not a GPU/model test.

## Remaining gates

1. Bind the completed CPU data gate to both exact training snapshots and run
   the exact recipe proof on both nodes. Do not start training if any fail.
2. After explicit 16-GPU resource/admission checks, run the isolated 60-step
   diagnostic. Record early and 10–59 window MFU using the original model-FLOP
   assumptions, compare same-step input hashes, losses, expert histograms and
   norm, and independently inspect both node exit codes and all QSA runtime
   observations. Any result remains provisional until full training and
   recovery are separately verified.
