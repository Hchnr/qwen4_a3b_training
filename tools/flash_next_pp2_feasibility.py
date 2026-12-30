"""Static PP2/EP8 feasibility accounting for Flash-Next; never a training recipe.

The inventory is user-owned, previously generated model metadata.  Estimates
exclude allocator padding, FSDP buckets, activations, temporary buffers, and
pipeline imbalance.  Optional verification calls the pinned Megatron rank
generator; it does not initialize distributed communication or run the model.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


def classify_inventory(inventory):
    buckets = defaultdict(lambda: {'elements': 0, 'bytes': 0, 'tensors': 0})
    tensors = inventory['tensors']
    for name, item in tensors.items():
        shape, dtype, size = item['shape'], item['dtype'], item['size']
        if not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape):
            raise ValueError('invalid tensor shape')
        n = math.prod(shape)
        if dtype == 'I64':
            if size != n * 8:
                raise ValueError('invalid integer tensor size')
            tag = 'integer_buffers'
        elif dtype != 'BF16' or size != n * 2:
            raise ValueError('unexpected tensor dtype or size')
        elif '.ngram_embedding.shard_' in name:
            tag = 'frozen_engram'
        elif match := re.match(r'^model\.language_model\.layers\.(\d+)\.', name):
            layer = int(match.group(1))
            if not 0 <= layer < 48:
                raise ValueError('unexpected trunk layer')
            tag = ('stage0_' if layer < 24 else 'stage1_') + ('expert' if '.mlp.experts.' in name else 'other')
        elif name.startswith(('model.visual.', 'model.language_model.embed_tokens.')):
            tag = 'stage0_other'
        elif name.startswith(('model.language_model.hyper_connection_mixer.', 'lm_head.', 'mtp.')):
            tag = 'stage1_' + ('expert' if '.experts.' in name else 'other')
        else:
            raise ValueError('unclassified model tensor')
        entry = buckets[tag]
        entry['elements'] += n
        entry['bytes'] += size
        entry['tensors'] += 1
    required = {'integer_buffers', 'frozen_engram', 'stage0_expert', 'stage0_other',
                'stage1_expert', 'stage1_other'}
    if set(buckets) != required or len(tensors) != inventory['tensor_count']:
        raise ValueError('model inventory incomplete')
    if buckets['frozen_engram']['tensors'] != 128 or buckets['frozen_engram']['elements'] != 51200245760:
        raise ValueError('unexpected frozen Engram inventory')
    return dict(buckets)


def candidate_groups():
    return {'dense_dp': [list(range(8)), list(range(8, 16))],
            'expert_ep': [list(range(8)), list(range(8, 16))],
            'expert_edp': [[rank] for rank in range(16)],
            'pipeline': [[rank, rank + 8] for rank in range(8)]}


def verify_pinned_groups():
    from megatron.core.parallel_state import RankGenerator
    order = 'tp-cp-ep-dp-pp'
    dense = RankGenerator(tp=1, ep=1, dp=8, pp=2, cp=1, order=order)
    expert = RankGenerator(tp=1, ep=8, dp=1, pp=2, cp=1, order=order)
    actual = {'dense_dp': dense.get_ranks('dp'), 'expert_ep': expert.get_ranks('ep'),
              'expert_edp': expert.get_ranks('dp'), 'pipeline': dense.get_ranks('pp')}
    if actual != candidate_groups() or dense.get_ranks('pp') != expert.get_ranks('pp'):
        raise ValueError('pinned Megatron rank mapping differs')
    return actual


def estimate(buckets, *, physical_sequence=2048, hidden=2560, global_packs=64):
    if (type(physical_sequence) is not int or physical_sequence < 1
            or type(hidden) is not int or hidden < 1 or type(global_packs) is not int
            or global_packs < 8 or global_packs % 8):
        raise ValueError('invalid candidate batch geometry')
    per_stage = {}
    for stage in ('stage0', 'stage1'):
        expert = buckets[stage + '_expert']['elements']
        other = buckets[stage + '_other']['elements']
        total = expert + other
        per_stage[stage] = {
            'logical_trainable_elements': total,
            'ideal_bf16_params_gib_per_gpu': total * 2 / 8 / 2**30,
            'ideal_fp32_grads_gib_per_gpu': total * 4 / 8 / 2**30,
            'ideal_fp32_master_m_v_gib_per_node': total * 12 / 2**30,
        }
    frozen = buckets['frozen_engram']['elements']
    microbatches = global_packs // 8
    payload = physical_sequence * hidden * 5 * 2  # four residual streams + original embeddings, BF16
    return {
        'candidate': 'PP2/EP8/DP8, EDP1, contiguous eight ranks per node',
        'per_stage': per_stage,
        'frozen_engram_gib_first_stage_node': frozen * 2 / 2**30,
        'frozen_engram_gib_first_stage_rank': frozen * 2 / 8 / 2**30,
        'baseline_frozen_engram_gib_per_node': frozen * 2 / 2 / 2**30,
        'global_packs': global_packs,
        'ga_per_stage': microbatches,
        'ideal_balanced_two_stage_pipeline_fraction': microbatches / (microbatches + 1),
        'hypothetical_boundary_bytes_per_rank_per_direction_per_microbatch': payload,
        'hypothetical_boundary_bytes_per_node_per_direction_per_update': payload * 8 * microbatches,
        'limitations': ['static inventory arithmetic, not measured allocations',
                        'boundary payload assumes four BF16 residual streams plus original embeddings',
                        'excludes metadata, auxiliary loss traffic, DP/EP collectives and pipeline imbalance',
                        'rank-to-node mapping and all model semantics must be verified at runtime',
                        'no 180B training or MFU result'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--verify-pinned', action='store_true')
    args = parser.parse_args()
    content = args.inventory.read_bytes()
    inventory = json.loads(content)
    buckets = classify_inventory(inventory)
    result = {'status': 'STATIC_ONLY', 'inventory_sha256': hashlib.sha256(content).hexdigest(),
              'inventory_revision': inventory['revision'], 'buckets': buckets,
              'groups': verify_pinned_groups() if args.verify_pinned else candidate_groups(),
              'pinned_groups_verified': args.verify_pinned, 'estimate': estimate(buckets),
              'training_authorized': False, 'mfu': None}
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
