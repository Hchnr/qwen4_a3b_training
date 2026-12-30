# GA2 real-data audit: node operator

This is preparation for the separate CPU/Gloo data-only gate; it does not run
training or authorize it. The operator is an additional independent launch
check, not a change to the verified fresh replay algorithm. Do not run until
the packed tiny and other workloads have finished on both nodes and CPU,
RAM, NFS and process ownership have been independently checked. A lock is
only cooperative; it cannot establish exclusive use or pressure safety.

## Prepare identities without reading real data

1. Independently review the exact checkout and these tools. Create a new
   node-local bundle on each node using `prepare_bundle.py`, with the same
   reviewed template and source tree. Compare bundle `run/source.sha256`
   and `audit/source/source.sha256` digests across nodes and against the
   reviewed source. `ga2_node_operator.py` checks all files in both manifests,
   exact file sets and the data/executable/launcher aliases; it rejects
   unmanifested files and symlinks. Independently verify the operator itself
   against the reviewed checkout's SHA, on both nodes, before executing it.
2. Independently verify the existing fresh-init proof and pin its actual SHA;
   SHA equality here is identity checking only, not a proof validity check.
   Bind the same source, run and proof hashes to a new, globally unique
   16–128 character session and its truthful UTC creation instant. Use a
   separate fresh session and data audit for 12 and 60 step attempts. The
   operator cannot prove uniqueness or that a human-supplied time is truthful.
3. Pin the same runtime Python, Megatron revision/environment and actual data
   configuration on both nodes. Check free space, cgroup memory, PSI and NFS
   activity, resource ownership, and a distinct free Gloo port for each phase.
   Do not treat `--exclusive-io-confirmed` or its advisory local flock as an
   exclusive reservation; these are operator assertions, not a scheduler.

## Execute only after the exclusive-I/O checks

Use the node-local Python to invoke a reviewed local copy of
`tools/flash_native4k/ga2_node_operator.py`. On each node supply all identity
arguments below, using NODE 0 or 1, a common master address and the same fresh
GA1 port. No `--execute` prints identity/command without reading Action58:

```
python ga2_node_operator.py --bundle BUNDLE --source-sha SOURCE_SHA \
  --run-sha RUN_SHA --proof PROOF --proof-sha PROOF_SHA \
  --session SESSION --created-utc CREATION_UTC --node NODE --phase ga1 \
  --master MASTER --port GA1_PORT --python PINNED_PYTHON --megatron PINNED_MEGATRON
```

Compare both printed identities. After independently verifying exclusive I/O,
execute the same command concurrently on both nodes with `--execute
--exclusive-io-confirmed`; capture each operator stdout/stderr and process
exit in fresh node-local paths. The trusted hashes and proof are checked again
after lock acquisition immediately before spawn. No shell command strings are
constructed from the arguments. Never reuse output directories or start only
one rank/node. Monitor both nodes' cgroup memory/PSI, NFS load, CPU and all
processes; on failure use verified process groups and coordinated termination.
Only after both nodes exit zero, repeat on both nodes using `--phase ga2` and
a fresh GA2 port, same session/time/source/run/proof/runtime. Do not launch
phase 2 after an incomplete phase 1.

Preserve all four local node audit directories, phase logs and exit files. Copy
the node1 directories and their manifests to a new consolidated node0 audit
root without overwriting node0; verify all four manifest SHAs from both nodes.
Run source-bound `ga2_admission.py` from the reviewed source with
`--audit-root CONSOLIDATED_AUDIT --target-root BUNDLE/run --source-sha256
SOURCE_SHA --audit-session SESSION --audit-not-before-utc CREATION_UTC` plus
`--ga1-node0-sha256`, `--ga1-node1-sha256`, `--ga2-node0-sha256` and
`--ga2-node1-sha256`. Record the source/manifest/proof SHAs, script SHA,
operator command and output, node process exits and gate output. Gate PASS
means only its stated real-data scope; it is not GPU admission, gradient
validation, checkpoint/restart proof, 2K GA4 equivalence or MFU.

Before a separately authorized GPU diagnostic run, follow the full
`B759_GA2_RUNBOOK.md`: first an independently admitted 12-step test and
numerical review, then a new bundle/session/data gate and fresh two-node
preflight/locks for the 60-step run. Full proof semantics, complete data
coverage and live resource safety are not established by this operator.
