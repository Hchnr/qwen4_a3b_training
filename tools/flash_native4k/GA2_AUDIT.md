# 4K GA2 data-only gate

This is a CPU/Gloo-only preparation; it does not launch training and has not
been run against real data. It requires a new node-local bundle from
`prepare_bundle.py`; that bundle includes `ga2-audit-node.sh` and
`ga2_admission.py` from the same source snapshot. Run the node script on
both nodes concurrently for phase `ga1`, then for phase `ga2`, with unique
ports and fresh output directories, after the active training has finished.
The script requires the same `QWEN_FLASH_NATIVE4K_SOURCE_SHA256` verified by
the existing GA1 audit. Each phase is exactly 60 updates, 16 ranks. Collect
and verify the resulting four node manifests, then run `ga2_admission.py` with
all four manifest SHA256s, the source snapshot SHA256, `--audit-session` and
`--audit-not-before-utc`. Set `QWEN_FLASH_AUDIT_SESSION` to the same unique
session before all four node/phase audits; its value must also equal the
training `QWEN_FLASH_B759_SESSION`. Use a new session and recorded UTC
creation time for each independent 12- or 60-step attempt. Never substitute
this result for import proof, gradient equivalence, GPU capacity or launch
admission. The separate launcher accepts explicitly selected guarded 12- or
60-step GA2 paths;
passing this CPU data gate alone never permits training.

The gate requires each rank's GA1 60-pack stream to equal the first 60 packs
of GA2's 120-pack stream, and audits all GA2 packs and 15 global per-update
denominators. The production loader's pack check uses sample token/label/mask
hashes, image patches and grids, sequence boundaries and padding; overlong
samples are errors. This compares the common data stream, not the optimizer
trajectory: GA1 and GA2 use different global batches. Inspect host memory and
I/O before running the audit because it stages twice as many 4K microbatches.
The 4K common-pack comparison does not prove alignment to any 2K stream; an
optional separate `compare_2k_ga2_admission.py` compares only the reported
common sample prefix. Session uniqueness and the truth of the provided
creation time remain caller responsibilities.
