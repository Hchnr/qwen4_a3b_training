# 8-attention allocator rounding diagnostic

Run a same-node 24-step baseline→candidate comparison using the exact core24/attn8 recipe and identical code, data, initialization and environment. The only intended setting change is `PYTORCH_ALLOC_CONF` from `expandable_segments:True` to `expandable_segments:True,roundup_power2_divisions:64`. The latter rounds allocation sizes into 64 intervals per power-of-two range to improve cache size reuse; it does not alter model arithmetic or enable CPU offload. It can increase live/reserved allocation size, OOM, change performance or floating point outcomes indirectly through scheduling. A single successful 24-step test cannot establish general stability.

On the previous master 8-attn run, allocator retry was 1 on rank 3 at step 2 (warmup) and 1 on rank 7 at step 7 (timed); other ranks zero, 0 OOM. Its rank maximum allocated was 70.650 GiB and reserved 75.795 GiB. 7-attn previously ran with no retry. Comparing `roundup_power2_divisions:64` against the same recipe and node is exploratory; success requires avoiding OOM, reducing retries across repeated trials and maintaining effective MFU/finite training. Stop on any failed lane and preserve all logs. 64 is a modest size-binning setting, not an estimate of actual memory overhead or guarantee of improvement.

[PyTorch 2.12 CUDA allocator docs](https://docs.pytorch.org/docs/2.12/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf) describe `garbage_collection_threshold` and rounding. In [the upstream source corresponding to this build](https://github.com/pytorch/pytorch/blob/0291f960b6/c10/cuda/CUDACachingAllocator.cpp), `garbage_collection_threshold` alone requires `allowed_memory_maximum` to be set; the default per-process memory fraction 1.0 makes that optional value empty. GC also excludes expandable segments. Adding a smaller hard memory fraction to activate GC changes another variable and risks OOM; this runner does not do so. The upstream source is evidence for the identified version, not proof of binary behavior: numerical and performance checks remain required.

The script holds the same local lock across both lanes, confirms no GPU compute apps before each, checks native backend and parsed configuration per rank, clears the higher-precedence legacy allocator alias, verifies immutable source before and after, audits 24 steps and computes effective MFU from original pack traces for steps 5–24. A failed lane/audit stops before the next. The pair comparison checks code/config, dataset pack trace fingerprints and initial parameter probes; these probes do not establish complete pixel and weight byte equality. Loss/grad statistics and all per-rank retry counts must be reported, not just MFU.

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
rev=FULL_COMMIT_HASH
export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
export QWEN35_GATE_GIT_REPO=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-allocator-retry-1229
bash "$b/src-$rev/tools/allocator_retry/run_pair.sh" "$rev" UNIQUE_PREFIX
```
