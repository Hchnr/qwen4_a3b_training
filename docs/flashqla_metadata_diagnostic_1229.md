# FlashQLA metadata diagnostic, Qwen3.5 BF16

The probe is off unless `QWEN35_FLASHQLA_METADATA_TRACE_DIR` is set. It
observes tensor identity/version and the pinned FlashQLA cache closure, without
changing keys, storing tensor references, or mutating training inputs. Per
rank/step it records each microbatch's GDN forward and checkpoint replay counts,
fallback chunk-index/chunk-offset hit and miss counts, and CPU time spent in
the wrapped calls. The CPU wall time includes Python instrumentation, possible
GPU synchronization and preceding asynchronous work; it is not an end-to-end
performance estimate. CUDA graph capture is not enabled in this diagnostic.

The 8-rank worker diagnostic, source `4ccb333`, two steps from the 16,128,
GBS32, GA4, 24-GDN-core-replay/8-attention-projection-retained recipe, completed
with exit 0. Every rank and each microbatch used the same contiguous packed
boundary object for all 24 GDN forwards and 24 replays: no unknown objects or
version changes. Every rank, in each step, recorded:

| Fallback cache | Hit | Miss |
| --- | ---: | ---: |
| chunk indices | 476 | 4 |
| chunk offsets | 380 | 4 |

Thus each cache missed once per microbatch; the other 860 lookups hit. In step 2,
the sum of wall durations recorded inside the eight miss calls ranged from
approximately 2.43 to 2.64 ms per rank. This does not establish the optimization
would save that duration, and the two diagnostic steps are not an MFU test.
Raw per-rank/step data and all eight rank logs are at
`/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/results/worker-flashqla-meta-diag-1229a/`.

Worker ran from node-reported UTC `2026-12-28T23:03:18` through
`23:07:03`. Master job `master-16128-core22-headag-attn7-validate24-1229a`
was active concurrently: its log contains completed updates from at least
`23:05:12` through `23:06:52` UTC. They therefore shared NFS during those
updates. The before and after master process/GPU snapshots are saved as
`worker-flashqla-meta-diag-1229a-master-{start,end}.snapshot` under the base
directory. The worker probe and rank logs were written to local `/tmp` until
the end of its run, but checkpoint/code/data reads still used shared storage.
Master throughput and training observations should retain this concurrency
qualification.

NeMo AutoModel's upstream [packed GDN metadata PR](https://github.com/NVIDIA-NeMo/Automodel/pull/3705)
reports an 8.5–8.7% improvement on an 8-H100 Qwen3.5-4B VLM recipe and a much
larger isolated 48-GDN microbenchmark improvement. Its baseline built metadata
per layer; the present 9B run already reuses metadata across layers, so those
numbers do not predict its throughput. The pinned FlashQLA
`prepare_varlen_metadata` could avoid the four per-step misses per cache, but
the diagnostic does not justify expecting 0.3–0.5 s/step improvement. Any
future change must preserve mutation/version checks, actual THD boundaries,
replay and interleaved microbatch ownership, and independently compare inputs,
loss and gradients.

Separately, `tools/analyze_flashqla_autocp_snapshot.py` evaluates the pinned
FlashQLA SM90 no-gate AutoCP model on the 640 real packs from steps 5–24 of
`master-16128-core24-headag-attn8-validate24-1229a`. It returned 0/640 selected
for intra-card CP, with 18–35 segments per pack and max segment length 1459.
These are cost-model outputs, not GPU timings or a numerical test; gate-driven
policies were not evaluated.
