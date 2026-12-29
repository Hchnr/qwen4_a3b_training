"""Read-only BF16 activation-size scenarios from existing execution-rank traces.

These are shape arithmetic, not measured allocator peaks or proven minimums.
"""
import collections
import json
from pathlib import Path

root = Path('/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/results/master-16128-core24-headag-attn8-validate24-1229a/trace')
by_execution_rank = collections.defaultdict(list)
for path in sorted(root.glob('dp_rank_*.jsonl')):
    for line in path.open():
        row = json.loads(line)
        if 5 <= row.get('iteration', 0) <= 24:
            patches = sum(t*h*w for t,h,w in row['grid'])
            by_execution_rank[row['execution_rank']].append((patches, row['iteration'], row['execution_microbatch']))
assert sorted(by_execution_rank) == list(range(8))
for rank, entries in sorted(by_execution_rank.items()):
    assert len(entries) == 80
    patches,step,micro = max(entries)
    h_bf16=patches*1152*2
    qkv_bf16=3*h_bf16
    fc1_bf16=patches*4304*2
    stats_fp32=patches*16*4
    print(json.dumps({'execution_rank':rank,'n':len(entries),'max_patches':patches,'step':step,'micro':micro,
                      'qkv_one_mib':qkv_bf16/2**20,'fc1_one_mib':fc1_bf16/2**20,
                      'output_plus_stats_all_27_gib':27*(h_bf16+stats_fp32)/2**30,
                      'fc1_plus_hidden_15_gib':15*(fc1_bf16+h_bf16)/2**30}))
