#!/usr/bin/env python3
"""Trace-hash dedup opportunity per pack; no tensor materialization or timing."""
import argparse
import collections
import hashlib
import json
import math
import statistics
from pathlib import Path

from qwen_sft.assets import inspect_weights
from qwen_sft.telemetry import dense_coefficients

BASE=Path('/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe')
TRACE=BASE/'results/master-16128-core24-headag-attn8-validate24-1229a/trace'
AUDIT=BASE/'master-16128-core24-headag-attn8-validate24-1229a-analysis/replay-audit.json'
BEST=BASE/'master-alloc64-57d6b5c-1229a-off-longer-audit/replay-audit.json'
MODEL=Path('/share-mixed/project/eai_pwm/models/Flora/Qwen3.5-9B')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=Path('/share-mixed/project/eai_pwm/home/hcr/tmp/q35-vision-dedup-analysis-1229/summary.json'))
args=parser.parse_args()
files=sorted(TRACE.glob('dp_rank_*.jsonl')); assert len(files)==8
per_step=collections.defaultdict(list)
for p in files:
    for line in p.open():
        row=json.loads(line)
        if row['iteration'] not in range(5,25):continue
        assert row['sequence_length']==sum(x['sequence_length'] for x in row['samples'])
        assert row['grid']==[g for s in row['samples'] for g in s['grid']]
        unique={}; group_samples=collections.defaultdict(list); original_patch=original_sq=original_images=0
        for sample in row['samples']:
            sizes=[math.prod(g) for g in sample['grid']]
            original_patch+=sum(sizes);original_sq+=sum(x*x for x in sizes);original_images+=len(sizes)
            # A complete sample's pixels + ordered grids are treated as one key.
            # This deliberately makes no claim about partial duplicate frames.
            key=(sample['pixels_hash'],tuple(tuple(g) for g in sample['grid']))
            unique[key]=sizes
            group_samples[key].append(sample)
        per_step[row['iteration']].append({
            'owner':row['rank'],'execution_rank':row['execution_rank'],'execution_microbatch':row['execution_microbatch'],
            'samples':len(row['samples']),'unique':len(unique),'patch':original_patch,'square':original_sq,
            'images':original_images,'unique_patch':sum(sum(v) for v in unique.values()),
            'unique_square':sum(sum(x*x for x in v) for v in unique.values()),
            'unique_images':sum(len(v) for v in unique.values()),
            'multiplicities':[len(v) for v in group_samples.values()],
            'multiple_provenance_groups':sum(len({(s['source'],s['index'],s['epoch']) for s in v})>1 for v in group_samples.values()),
            'multiple_window_key_groups':sum(len({s['key'] for s in v})>1 for v in group_samples.values())})
assert len(per_step)==20
for k,rows in per_step.items():
    assert len(rows)==32 and {(x['execution_rank'],x['execution_microbatch']) for x in rows}=={
        (rank,mb) for rank in range(8) for mb in range(4)}
allrows=[r for rows in per_step.values() for r in rows]
sums={k:sum(r[k] for r in allrows) for k in ('samples','unique','patch','square','images','unique_patch','unique_square','unique_images')}
cfg=json.loads((MODEL/'config.json').read_text())
record=inspect_weights(MODEL)
weights={name:math.prod(r.shape) for name,r in record.items() if len(r.shape)>=2}
coef=dense_coefficients(cfg,weights)
stem=sum(v for k,v in weights.items() if k.startswith('model.visual.patch_embed.'))
def vision(patch,square,stem_adjust):
    return (coef['vision_per_patch']-2*stem*stem_adjust)*patch+coef['vision_per_merge']*(patch//coef['merge_unit'])+coef['vision_quadratic']*square
original_v=vision(sums['patch'],sums['square'],False)
original_v_corrected=vision(sums['patch'],sums['square'],True)
unique_v_corrected=vision(sums['unique_patch'],sums['unique_square'],True)
aud=json.loads(AUDIT.read_text()); best=json.loads(BEST.read_text())
assert aud['input_fp_sha256']==best['input_fp_sha256']
assert aud['timed_packs']['pack_count']==640
assert sums['patch']==aud['timed_packs']['vision_tokens']*coef['merge_unit']
total_tf=aud['useful']['useful_tflop_sum']
assert math.isclose(original_v/1e12,total_tf*aud['useful']['useful_flops_share_percent']['vision']/100,rel_tol=1e-12)
old_tf=total_tf-(original_v-original_v_corrected)/1e12
new_tf=old_tf-(original_v_corrected-unique_v_corrected)/1e12
target_s=(new_tf/20)/(8*989.4*0.5)
per_pack_unique=[r['unique']/r['samples'] for r in allrows]
out={'trace_owner_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
     'matched_input_fingerprint':aud['input_fp_sha256'],'range':[5,24],'packs':len(allrows),'counts':sums,
     'unique_sample_key_fraction':sums['unique']/sums['samples'],
     'unique_sample_key_fraction_per_pack_range':[min(per_pack_unique),max(per_pack_unique)],
     'unique_patch_fraction':sums['unique_patch']/sums['patch'],
     'multiplicity_histogram':dict(sorted(collections.Counter(x for r in allrows for x in r['multiplicities']).items())),
     'multiple_provenance_groups':sum(r['multiple_provenance_groups'] for r in allrows),
     'multiple_window_key_groups':sum(r['multiple_window_key_groups'] for r in allrows),
     'patch_per_pack_original_range':[min(r['patch'] for r in allrows),max(r['patch'] for r in allrows)],
     'patch_per_pack_unique_range':[min(r['unique_patch'] for r in allrows),max(r['unique_patch'] for r in allrows)],
     'vision_original_tf':original_v/1e12,'vision_original_stem_corrected_tf':original_v_corrected/1e12,
     'vision_unique_stem_corrected_tf':unique_v_corrected/1e12,'old_corrected_total_tf':old_tf,
     'hypothetical_dedup_corrected_total_tf':new_tf,'new_flops_fraction':new_tf/old_tf,
     'dedup_50percent_target_seconds':target_s,
     'baseline_50percent_target_seconds':(old_tf/20)/(8*989.4*0.5),
     'baseline_step_seconds':best['steady']['seconds']/20,
     'necessary_step_reduction_seconds':best['steady']['seconds']/20-target_s,
     'per_step':{str(k):{x:sum(r[x] for r in rows) for x in sums} for k,rows in sorted(per_step.items())},
     'method':'Hash/grid-only proxy. Actual tensors, runtime, uniqueness, values and gradient parity not verified. Assumes one complete vision call per sample key within its own pack, exactly one output expansion, and no other FLOP changes. Useful FLOPs exclude recompute, indexing and reductions; optimizer semantics and mixed phase runtimes may differ.'}
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('trace_owner_files','per_step')},indent=2))
