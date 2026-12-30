# BF16 Megatron MFSDP tiny QSA dtype observation

On 2026-12-30, a local two-GPU, EP1/DP2 diagnostic ran two independent A arms
with identical seeds and metadata-only hooks. The synthetic random Flash-Next
proxy has 48 trunk layers, 12 trunk QSA indexers, one MTP QSA indexer, real
Top-10 routing, a frozen Engram table, BF16 `Float16Module` inside Megatron
MFSDP v2, and trunk/vision/MTP activation replay. Input is a synthetic 96-token
image-text sample. There is no optimizer step, checkpoint, full-size model,
WORLD16 topology, real SFT data or MFU measurement. The failed shared-teacher
candidate was not enabled or included in the baseline source.

Each rank observed 26 QSA KL calls: 13 in the initial forward and 13 during
replay. Every observed `index_q`, document `index_keys`, teacher Q and teacher K
tensor was `torch.bfloat16`. Both processes reported
`torch.backends.cuda.matmul.allow_tf32=True`, matmul precision `high`,
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` and unset `NVIDIA_TF32_OVERRIDE`. This
establishes the values for this tiny run only; previous full training traces did
not capture the index tensors or TF32 property and are not retroactively proven.

All selections were `QSASelection` with configured sparse backend `flex`; the
observer did not see the dense child and conservatively labels every call
`SPARSE_OR_UNKNOWN`. Each rank log independently contains 26 warnings that
FlexAttention compilation failed and fell back to dense masked attention. The
configured dense child class was `TEDotProductAttention`, but that child was not
observed; no claim is made about an individual CUDA kernel or 2K backend.

Both guarded arms and all four rank processes exited 0. Per rank, initial
parameter and input SHA-256, all recorded loss outputs and QSA metadata, loaded
module hashes, and all 2,514 gradient tensors were bitwise equal across A/A.
The rank-local numerator was 843.0990600585938 for rank 0 and
842.4605712890625 for rank 1. Both A arms contained the same instrumentation;
this does not establish equivalence to an uninstrumented run, nor does it test
the candidate. The earlier candidate bitwise failure and training hard guard
remain in force. Peak PyTorch allocated memory was 0.572 GiB per rank; GPU
monitor reports include other allocator/context memory.

Executed source was branch `hcr/flash-next-qsa-dtype-tiny-1230` at `63a8e02`.
The 122-file source manifest SHA-256 was
`88b1934da689a15423806559797e7e7b719504b3dcfa980a5000a27356df1cda`;
the pinned Megatron checkout was clean at
`5c5da125f91bad5503894347972bfd876f38e60d`, with pre- and postflight checks.
Logs, source bundle, manifest, per-rank dtype and backend records, A/A report,
guard results and four gradient-file SHA-256 values are archived in
`outputs/flash-next.bbCEKuZ4/runs/qsa-dtype-mfsdp-tiny-aa-20261230.tar.gz`,
archive SHA-256 `7acec9ae03965f334faad86d0d529121f05095d8425982d61854398db7b8a7b6`.
The four approximately 59 MiB raw gradient files are retained only on the
master node at `/tmp/qsa-dtype-tiny-audit-1230/{a,b}/`, not in that archive.
