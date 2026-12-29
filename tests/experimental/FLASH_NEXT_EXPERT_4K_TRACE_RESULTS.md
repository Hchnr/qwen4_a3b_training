# Physical expert assignment simulation on native 4K traces

The unchanged 4K GA1 experiment's step 2–3 routes from both EP8 groups fitted
one common static 512-expert mapping per layer; step 4–60 was held out. The
comparison also applies the existing mapping fitted on the separate 2K GA4
step 2–3 traces. Each node contributes 2,793 layer-steps (49 layers × 57
steps). The simulation sums each EP group's 8 source ranks' assignment counts,
including padding; it reports max physical expert-rank assignments divided by
the EP-group mean. Tails use the sorted index `int(q * (n - 1))`.

| Placement | Node 0 P50 / P95 / P99 / max | Node 1 P50 / P95 / P99 / max | Improved layer-steps, node 0 / 1 |
|---|---|---|---|
| Original contiguous | 1.399 / 1.760 / 1.817 / 1.866 | 1.422 / 1.762 / 1.855 / 1.913 | — |
| Fit on 2K step 2–3 | 1.154 / 1.340 / 1.429 / 1.452 | 1.178 / 1.424 / 1.465 / 1.518 | 2655 / 2553 |
| Fit on 4K step 2–3 | 1.121 / 1.294 / 1.477 / 1.504 | 1.124 / 1.315 / 1.435 / 1.482 | 2733 / 2711 |

The data are repeated from a fixed small set of actual samples, and do not
demonstrate independent-data generalization. This is not an estimate or
measurement of runtime or MFU: kernel scheduling, rank communication, the
cost of router column remapping and startup migration are unmeasured. Aggregate
top-10 counts cannot prove that every token was routed exactly 10 times.
Furthermore, native4k's full 60-step job had exit 143 at observer shutdown;
these are preserved completed-step router records, not successful final exit.

Reproduce with:

```sh
python tools/flash_next_placement_trace_compare.py \
  --four-k-root /tmp/flash-native4k-ce64-f683-final \
  --two-k-layout /tmp/flash-next-router-analysis-1230/ga4-heldout-steps4-60.json \
  --output /tmp/flash-next-router-analysis-1230/native4k-vs-2k-placement.json
```

Result SHA256: `00aaa35b7ba9e64cdb53b1cafaf308dec8b3fb38187b6523300866ea4ea55d8d`.
2K mapping source SHA256:
`30c642d618172a22250708ce4cdd9914ddd59d08313a0ed8d3e19d664c787c05`.
The result embeds per-rank source SHA256 and the 4K fit as the 49-layer
`expert_mapping_hypothesis`, enabling reproduction and bounded no-checkpoint
diagnostic input. It is not a checkpoint layout or production deployment.
