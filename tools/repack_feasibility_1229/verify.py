#!/usr/bin/env python3
"""Check sample metadata bijection and create proposed token/grid/patch offset ledger."""
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent
TRACE = Path('/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/master-profile-16128-core24-attn8-headag-rank06-1229a-capture/trace-owners')
result = json.loads((ROOT / 'result-step5.json').read_text())
source = {}
orig_groups = collections.defaultdict(list)
for p in sorted(TRACE.glob('*.jsonl')):
    assert result['input_files'][p.name] == hashlib.sha256(p.read_bytes()).hexdigest()
    for line in p.open():
        row = json.loads(line)
        if row['iteration'] != result['iteration']:
            continue
        assert sum(s['sequence_length'] for s in row['samples']) == row['sequence_length']
        assert [g for s in row['samples'] for g in s['grid']] == row['grid']
        orig_groups[row['execution_microbatch']].append(row)
        for idx, s in enumerate(row['samples']):
            key = (row['rank'], row['global_id'], idx)
            assert key not in source
            source[key] = s

seen, pack_summaries, ledger = set(), [], []
for bin_index, b in enumerate(result['candidate_bins']):
    token_offset = frame_offset = patch_offset = attention_work = 0
    for sample in b['samples']:
        key = tuple(sample['identity']); assert key not in seen
        seen.add(key); original = source[key]
        for k in ('source','input_ids_hash','labels_hash','mask_hash','pixels_hash','grid','sequence_length'):
            assert sample[k] == original[k], (key,k)
        assert sample['sample_global_id'] == original['global_id']
        sample_patch_count = sum(math.prod(g) for g in sample['grid'])
        assert sample_patch_count == sample['patches']
        doc = {'identity':key, 'token_start':token_offset, 'token_end':token_offset+sample['sequence_length'],
               'frame_start':frame_offset, 'frame_end':frame_offset+len(sample['grid']),
               'patch_start':patch_offset, 'patch_end':patch_offset+sample_patch_count}
        token_offset = doc['token_end']; frame_offset = doc['frame_end']; patch_offset = doc['patch_end']
        attention_work += sum(math.prod(g)**2 for g in sample['grid'])
        ledger.append({'pack':bin_index, **doc})
    assert token_offset == b['tokens'] and patch_offset == b['patches'] and token_offset <= 16128
    assert 19 <= len(b['samples']) <= 20
    pack_summaries.append({'pack':bin_index,'token_count':token_offset,'padding':16128-token_offset,
                           'frames':frame_offset,'patches':patch_offset,'frame_patch_squares':attention_work})
assert seen == set(source) and len(seen)==628
baseline_patch = [max(sum(math.prod(g) for g in row['grid']) for row in orig_groups[i]) for i in range(4)]
candidate_patch = [max(x['patches'] for x in pack_summaries[i:i+8]) for i in range(0,32,8)]
baseline_sq = [max(sum(math.prod(g)**2 for g in row['grid']) for row in orig_groups[i]) for i in range(4)]
candidate_sq = [max(x['frame_patch_squares'] for x in pack_summaries[i:i+8]) for i in range(0,32,8)]
out = {'samples_bijective':len(seen),'same_source_and_per_sample_token_label_mask_pixel_hashes':True,
       'same_sample_grid_order':True,'pack_summaries':pack_summaries,'sample_offsets':ledger,
       'baseline_patches':baseline_patch,'candidate_patches':candidate_patch,
       'baseline_patch_squares':baseline_sq,'candidate_patch_squares':candidate_sq,
       'patch_max_sum_reduction_percent':100*(1-sum(candidate_patch)/sum(baseline_patch)),
       'patch_squared_max_sum_reduction_percent':100*(1-sum(candidate_sq)/sum(baseline_sq)),
       'limitations':'Metadata only; no input tensors materialized. Position IDs, actual attention and multimodal outputs/gradients remain unverified.'}
(ROOT/'result-step5-ledger.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('pack_summaries','sample_offsets')},indent=2))
