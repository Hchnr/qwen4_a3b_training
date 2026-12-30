# QSA teacher precast: source-bound WORLD16 diagnostic preparation

This is a **prepared-only**, default-off, node-local no-save diagnostic. It
does not authorize training or replace the original integrity proof, its
independent report, shard verification, or WORLD16 fresh replay. No FP8,
router, data, model configuration, optimizer arithmetic or checkpoint policy
is changed. The source is based on the c26 diagnostic supervision revision
`dee977d` plus the previously tested precast implementation `c5ae192`.

## Preparation and measured scope

- `precast_mode.py` requires an explicit `0`/`1` in the experimental launch
  chain; the training-side switch itself remains default off. Mode `1` requires
  implicit-dense QSA, node-local output and no checkpoint.
- Preflight identity and its proof/environment subprocesses, guard config,
  each rank's actual environment/registration, local ready file and both nodes'
  authenticated rank barrier bind the same value. A missing, invalid or mixed
  value fails closed before training GO. The pre-wrap WORLD agreement is an
  independent final check, not a replacement for launch admission.
- On both nodes, the pinned c22 template and c26 supervision components were
  used to build a mode-1 **dry bundle** `c90102`. Its source SHA was
  `c321576d7d77c7364b803c6472d9116d5ea95fd3c2e018c00c51154a14be050f`; the
  only 14 changed/new entries are the listed precast and guard overlay files.
  Configs and five fresh-replay algorithm-bound files were unchanged. Both
  no-GPU local proof/recipe checks exited zero. These checks did not rehash
  all 16 large shards or perform WORLD16 replay. No token or GO was created.
- A deliberately mixed-mode `c90101` dry build and a deliberately tampered
  `c90103` are negative evidence and **must never be launched**. In the latter,
  checksum rejection prevented the completion seal and both supported start
  paths refused to run. Use a new, unique attempt for any future run.
- CPU contracts cover mode parsing, local guard/rank mismatch, peer admission
  mismatch, WORLD2 Gloo agreement, source tampering, private preflight logs and
  signal cleanup. Separate mode-0 and mode-1 2-rank Gloo launcher contracts
  include successful completion and two signal paths. These are not NCCL or
  WORLD16 validation. Earlier 2K/EP1/DP2 tiny A/A/B/B passed bitwise, while
  real EP8, optimizer behaviour, sparse fallback and MFU remain untested.

## Construct a new attempt on each node

Build the **same committed source** on both nodes, and use the same new
attempt ID, source snapshot, data pins, unique data/admission ports, and mode
on both. The base builder accepts only the verified `c22` template and c26
components. For example, with a fresh `cNN` and four non-conflicting ports:

```text
python build_ga_attempt.py --source /tmp/flash-ga4-omp16-c22 \
  --destination /tmp/flash-ga4-omp16-cNN --component-dir /tmp/flash-ga4-omp16-c26/run \
  --old-id c22 --new-id cNN --old-data-port 39541 --old-admit-port 39542 \
  --new-data-port NEW_DATA_PORT --new-admit-port NEW_ADMISSION_PORT
python build_precast_attempt.py --destination /tmp/flash-ga4-omp16-cNN \
  --candidate-root /absolute/path/to/this/committed/source --precast-mode 1
```

Both builders must finish successfully. Recheck source and outer manifests,
the fixed GA pins, candidate/parent source hashes, the proof and independent
report, the actual venv and Megatron identities, and the five live replay
algorithm files against the independent audit. Ensure all shard names exist;
do not confuse this with per-shard hash verification. Use original paths and
unmodified proof; any mismatch requires a new independent audit/proof, not an
edited proof. Keep tokens local, secret and out of logs/archives.

Before GO, confirm old process identities are terminal, both nodes' 16 GPUs,
cooperative locks and unique ports are actually available, cgroup/host memory
and local output checks pass, and both node identities agree on mode, source,
recipe, data, proof and session. Generate the existing authenticated fresh
preflight and rank admission, verify all ranks register their **actual** mode,
and execute normal shard verification plus WORLD16 fresh replay. Incomplete
checks or external signals mean stop and preserve the diagnostic evidence.

For an exploratory mode-1 run use c26's exact 2K, MBS1, GBS64, GA4,
EP8/EDP2, OMP16, BF16, CPU AdamW and fixed repeated Action58 work. Monitor
first-step loss, grad norm, skipped/NaN counts, each rank's memory and exits.
Use that run's own trace/router/runtime and elapsed time for non-padding
tokens/s and the established conditional model-FLOP MFU; label short windows,
model assumptions, abnormal exits and missing geometry. Never present physical
tokens/s or hardware counters as effective MFU.

A single exploratory mode-1 run is not a controlled speedup proof. For a
proper comparison build fresh, identical-source mode-0 A/A and mode-1 B runs
with matching sample geometry, seeds, recipe, OMP and tracing. Require the
pre-registered numerical and runtime criteria, then measure a separate 50-step
steady window and normal exits. Full-model precast numerics, sparse fallback,
checkpoint save/recovery and 20% MFU remain unproven.
