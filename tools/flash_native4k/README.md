# Native 4K diagnostic preparation

For this b759-derived GA2 branch, use `B759_GA2_RUNBOOK.md` and
`GA2_AUDIT.md` for the current launcher and 12/60-step admission; the older
GA1 launch examples below describe the historical baseline only and are not
accepted by this branch's launcher.

Status: CPU unit-tested configuration and audit tooling only. No 4K real data,
proof preflight, GPU, numerical gradient equivalence or throughput has been tested.
The prior 2K GA audit does not validate this changed 4K workload. Do not begin
while another training run uses the two nodes.

`resolved.py` checks all resolved settings relative to the measured 2K GA4 run.
Native fixed Action58, BF16, fixed 4096 padding, packing, full samples and frozen
Engram are retained. GA1 tests GBS16 and GA2 tests GBS32; neither has the same
update trajectory as GA4. The project builder explicitly re-enables gradients for the QSA indexers and
checks that only Engram is frozen. The existing rank0 parameter audit records
39 trainable indexer parameters and a single frozen Engram table; it does not
by itself prove that each indexer parameter received a nonzero KL update.

Run `run_cpu_audit_node.sh` concurrently on both nodes, separately for the 2K GA4
and the 4K GA1 configurations, choosing unique ports and output directories.
Set `FLASH_NATIVE4K_PYTHON` and `FLASH_MEGATRON_CHECKOUT` to the pinned runtime
and checkout. The script hides GPUs, uses 16 CPU/Gloo ranks and preserves per-rank
JSONL including complete failure traceback; it reads actual data so run only
when resources and I/O are available. Collect both nodes' rank00–15 files into
separate base and candidate directories, then run `compare_audits.py --base ...
--candidate ...`. It validates individual sample identity, input/label/mask and
pixels/grid, segment boundaries and CE/MTP/QSA counts. It compares the common
per-rank sample prefix; it does not prove complete data coverage, gradient
identity, training performance or model correctness.

Run `proof_check.py --config ... --init ... --proof ... --ga 1` on each node
with the pinned environment after the current run ends. It checks source import
proof and no-save recipe, separately from the new data audit. A successful
import proof alone does not validate 4K data. Rebuild source manifests, perform
fresh resource/peer admissions and verify the 4K data before a GPU run. Existing
measured GA4 `train_node.sh` rejects 4K config; its GA2 gate is tied to the old
2K audit. Do not reuse that gate as 4K evidence or bypass it. Prepare a new guarded
4K launcher and evidence bundle before running.

The QSA indexer shape-only bypass applies up to 2051 physical positions for
budget 2048 and compression 4. A 4096 physical pack exercises the hard-selection indexer path even
if real segments are short; the 2K shortcut also retains the differentiable KL
indexer projection. Thus 2K runtime QSA and estimated FLOPs cannot establish
4K behavior. Record the actual backend and optimizer, host memory, all GPU memory
and allocation retries. 4K has not been shown to fit; 2K rank0 recorded peak
61,315 MiB allocated and 78,296 MiB reserved out of 81,559 MiB. Reserved includes
reusable cache, so it cannot prove either success or OOM. GA2 stages twice as many
4K CPU microbatches per update as GA1; verify both host pressure and data bounds.
Never substitute physical throughput or simulated packing for measured effective
MFU. Sequence budget errors abort with identity and full exception chain: never
truncate, replace with synthetic long contexts, or silently discard failures.

## Packed QSA prototype

The isolated source branch contains a packed shortcut for main-attention hard
selection only. It is disabled by default. The separate
`flash_next_16gpu_native4k_ga1_shortcut_diagnostic.toml` explicitly enables it;
the enabled setting is included in the run fingerprint and strict snapshot. `_packed_lengths` first validates every query/key offset and
binds their tensor identity and mutation versions. If all physical segments,
including padding, satisfy `floor(length / compress_ratio) <= block_topk`,
with force-sparse disabled, attention can use the all-blocks dense sentinel.
Ordinary in-place mutation or replacement of offsets, an oversized segment or
forced sparse mode retain the original selection path. This assumes offsets are
project-owned and immutable after validation: version counters cannot detect
`.data` writes or modification through external/raw pointers, so the check is
not a security or arbitrary-untrusted-tensor boundary. The separate differentiable KL indexer and loss
always run; no claims about 4K speed or GPU equivalence have been made.

Toy CPU tests compare Megatron-native masked attention with the candidate main
forward and gradients, plus KL/indexer gradients; they include the boundary,
padding and fallback cases. Production readiness requires actual multi-rank
4K BF16 forward/backward and optimizer-update equivalence, QSA/backend tracing,
real data audit, resource admission, and measured effective throughput.

## Bounded rank0 real-window probe

On the controller, 3 fixed rank0 windows from sources 27, 30 and 52 were read
once and encoded independently at 2048 and 4096 with `truncation=False`. Their
input, label, mask, image patches and grid matched the archived per-sample
trace for both budgets. Four reconstructed 2K packs also matched the original
pack hashes and boundaries. Three 4K packs were formed in memory from repetitions
of those same 3 windows, with 11,610 non-padding out of 12,288 positions (94.48%)
and 3,949 CE/MTP supervised positions each. None of the 3 windows overflowed.
This is a tiny repeated-window result, not an estimate of training coverage,
WORLD16 behavior, throughput or MFU.

The result log was kept locally at `/tmp/flash-native4k-realprobe-1230.jsonl`,
SHA-256 `8e23980ba75702ddd9b6eb0736213337043b0098275ca1aec7a63f78dfbeeeda`.
The input trace SHA-256 was
`9d0e0a4031eb5bdf7931f97eaa3fb2a13ca00096d17f826ed4514ebac6c4762e`.
The probe was subsequently amended only to include stage/source/budget context
on failures; the successful result log remains the original execution.

Reproduce on the controller using the three **explicit** Arrow cache paths
identified from the training loader's existing memory maps. This reads selected
metadata batches and only the three window sources; it does not enumerate all 58
source catalogs or episode directories. It uses a 3-source registry, so it is
not a substitute for full loader admission. Substitute unique `/tmp` outputs:

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src
PYTHON=/path/to/pinned/venv/bin/python
TRACE=/path/to/archived/rank0/trace.jsonl
"$PYTHON" tools/flash_native4k/identify_cached_windows.py --trace "$TRACE" \
  --cache "$CACHE0" "$CACHE1" "$CACHE2" --output /tmp/native4k-matches.json
"$PYTHON" tools/flash_native4k/targeted_real_probe.py --trace "$TRACE" \
  --matches /tmp/native4k-matches.json --output /tmp/native4k-result.jsonl
```

The full source loader CPU audit remains a separate operation. After current
training is finished, prepare identical, independently hashed code/config
snapshots on both nodes and execute `run_cpu_audit_node.sh` once per node for
2K GA4, then once per node for native 4K GA1, with distinct ports and new local
output directories. Each invocation uses eight CPU/Gloo processes, 16 total;
it makes no CUDA calls. Retain both node-local logs and exit codes, collect all
16 rank JSONLs per configuration, and run `compare_audits.py`. This invokes the
production loader, including its 58-source validation and episode metadata I/O;
it must not run concurrently with the current training experiment. A successful
result checks sampled input identities and denominators, not gradient equivalence
or a permission to run a GPU training job.

## Raw 4K GA1 no-save launch preparation

`prepare_bundle.py` copies the checked-out config and Python source to a new
node-local directory, installs the isolated launcher and the previous run's
peer/resource sidecars, and creates distinct SHA-256 manifests for the launch
source and audit source. It copies no resource admissions, peer token, model
weights or training output and never starts a process. Example, on the
controller; deploy identical bundle bytes to the same new `/tmp` path on both
nodes **after the active run finishes**:

```bash
python3 tools/flash_native4k/prepare_bundle.py \
  --repo /tmp/flash-next-native4k-1230 \
  --template /tmp/flash-ga4-aa-serial-5ersEVVz \
  --output /tmp/native4k-bundle-UNIQUE
```

On each node, after A/A termination and resource release, export the pinned
runtime as `FLASH_NATIVE4K_PYTHON`, the pinned Megatron checkout as
`FLASH_MEGATRON_CHECKOUT`, and the SHA-256 of
`audit/source/source.sha256` as `QWEN_FLASH_NATIVE4K_SOURCE_SHA256`. Run the
following on both nodes simultaneously, with `NODE=0` or `1`, a reachable
`MASTER` and an available port. Repeat for candidate with a different port:

```bash
bash "$BUNDLE/run/audit-node.sh" "$BUNDLE" reference "$NODE" "$MASTER" "$PORT"
bash "$BUNDLE/run/audit-node.sh" "$BUNDLE" candidate "$NODE" "$MASTER" "$PORT2"
```

Each audit starts eight CPU/Gloo ranks and uses the original 58-source loader;
its local output includes every rank JSONL, log, exit code and a node manifest.
It performs no GPU work. Collect both node directories and both node manifests
for each phase into the same `audit` tree on both nodes. Four successful node
exits and complete records are required. Its gate recomputes per-update global
CE/MTP/QSA denominators, validates source and node manifests, and compares the
common real sample prefix across configurations; overlength failures do not
pass the gate. Gradient equivalence and GPU capacity remain untested.

On each node, separately run `run/proof-check.py --config` with the raw 4K GA1
config, `--init` pointing to the pinned imported checkpoint, `--proof` to its
verified import proof, and `--ga 1`, using the pinned runtime and Megatron
checkout. Do not use the proof for another data or source snapshot. The proof
checks import and no-save recipe only. Obtain fresh independent resource/peer
admissions and a fresh peer token; the bundle intentionally creates neither.

The launcher accepts only the raw 4K GA1 config: the opt-in shortcut is a later,
separate comparison. Export `QWEN_FLASH_NATIVE4K_AUDIT_ROOT` and
`QWEN_FLASH_NATIVE4K_SOURCE_SHA256`, plus the SHA-256 of each collected
`reference-node{0,1}-manifest.sha256` and `candidate-node{0,1}-manifest.sha256`
as the corresponding `QWEN_FLASH_NATIVE4K_REFERENCE_NODE{0,1}_SHA256` and
`QWEN_FLASH_NATIVE4K_CANDIDATE_NODE{0,1}_SHA256` variables. Set a unique
`QWEN_FLASH_MFU_SESSION`. After all checks, start both nodes concurrently:

```bash
bash "$BUNDLE/run/start-node.sh" "$BUNDLE/run" "$NODE" "$TRAIN_PORT" \
  "$CHECKPOINT" "$PROOF" "$FRESH_TOKEN_FILE"
```

The launcher preserves the existing 2K path and gate, additionally requiring
all new 4K source and data checks before it can start GPU work. It requests 60
fresh no-save steps and the 10–59 measured window. The actual 4K data audit,
import preflight, resources, memory fit and MFU are not yet verified.

## GA2 audit review

The GA2 data gate checks 60 updates on all 16 ranks for each of 4K GA1 and
4K GA2. GA1's 60 packs per rank must equal GA2's first 60 packs, while all
120 GA2 packs per rank are separately checked. This does not compare to 2K;
the returned `reference_2k_alignment` is `NOT_TESTED`.

Fresh audits from this revision require one real image grid and its matching
visual tokens, image patch width, original sample hashes and ordered document
boundaries. The audit logs per-sample MTP counts. The GA2 gate independently
derives CE, MTP and each of the 13 QSA denominator counts, verifies all-rank
global sums and sample rank/source identity, and rejects missing or malformed
records. These checks rely on the pinned encoder source and processor assets:
the encoder disables truncation and aborts budget overflow. Source-bound logs
show that the packed tensors match the encoded samples; they are not a
standalone proof of raw media decoding or model gradient equivalence.

`compare_2k_ga2_admission.py` separately validates fresh 2K GA4 and 4K GA2
audits and compares the per-rank common prefix of full sample records in
original order, without requiring equal pack boundaries. Its output states
how many samples on each side extend past the compared prefix. It is an
independent data-only check and is not automatically wired into another
branch's launcher. Updated audit and gate scripts require new node manifests
and fresh audits; old manifests cannot satisfy the new schema. Do not treat a
CPU data gate as a GPU memory, numerical stability, or MFU measurement.

For a new audit, create one unique run session identifier (16–128 ASCII
letters/digits/`_.-`) and record the UTC session start before either phase.
Set `QWEN_FLASH_AUDIT_SESSION` identically on both nodes and both audit phases;
the rank start records include that session and an actual UTC start time.
Both `ga2_admission.py` and `compare_2k_ga2_admission.py` require
`--audit-session` and `--audit-not-before-utc`, and reject mismatched sessions,
timestamps before the session start and timestamps over two minutes in the
future. The launcher and preflight must bind those arguments to the **same
unique training session and its recorded creation time**; these scripts cannot
prove that the caller did not reuse a session identifier or supply an old
cutoff. Missing session/timestamp fields in historical records fail closed.
