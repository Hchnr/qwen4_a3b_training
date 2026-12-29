#!/usr/bin/env python3
"""Cross-check sampled Flash Next forward geometry against the MFU proxy.

This is not an independent GPU instruction count or a backward FLOP audit.
The QSA collector itself derives some useful geometry from valid lengths.
"""
import argparse
from collections import Counter
import glob
import hashlib
import json
from pathlib import Path

from tools.estimate_flash_mfu_window import qsa_proxy


def verify(roots, model_path, first, last, ga, ranks_per_node, seqlen):
    if not roots or first < 1 or last < first or ga < 1 or ranks_per_node < 1 or seqlen < 1:
        raise ValueError('invalid window or topology')
    model_bytes = model_path.read_bytes()
    model = json.loads(model_bytes)
    text = model['text_config']
    ratio, budget = text['indexer_compress_ratio'], text['indexer_budget']
    layers = sum(kind == 'full_attention' for kind in text['layer_types']) + text['mtp_num_hidden_layers']
    vocab, merge = text['vocab_size'], model['vision_config']['spatial_merge_size'] ** 2
    counts, hashes, mismatches = Counter(), {}, []
    for node, root in enumerate(roots):
        for rank in range(node * ranks_per_node, (node + 1) * ranks_per_node):
            for step in range(first, last + 1):
                pattern = str(root / f'flash_mfu_runtime/iter_{step:07d}/rank_{rank:05d}_*.json')
                matches = glob.glob(pattern)
                if len(matches) != 1:
                    raise ValueError(f'expected exactly one runtime audit: {pattern}')
                path = Path(matches[0]); data = path.read_bytes()
                hashes[str(path)] = hashlib.sha256(data).hexdigest()
                audit = json.loads(data)
                if (audit['rank'] != rank or audit['iteration'] != step
                        or audit['gradient_accumulation'] != ga or len(audit['microbatches']) != ga):
                    raise ValueError('runtime rank, iteration or GA mismatch')
                qsa, heads, vision = (audit[key] for key in ('qsa_observations', 'head_observations', 'vision_observations'))
                if len(qsa) != ga * layers or len(heads) != ga or len(vision) != ga:
                    raise ValueError('runtime observation count is incomplete')
                if Counter(row['microbatch_index'] for row in qsa) != Counter({i: layers for i in range(ga)}):
                    raise ValueError('QSA per-microbatch coverage mismatch')
                names_by_microbatch = []
                for index in range(ga):
                    rows = [row for row in qsa if row['microbatch_index'] == index]
                    names = {row['name'] for row in rows}
                    if (len(names) != layers or sum(bool(row['mtp']) for row in rows)
                            != text['mtp_num_hidden_layers']):
                        raise ValueError('QSA layer identities or MTP coverage mismatch')
                    names_by_microbatch.append(names)
                if any(names != names_by_microbatch[0] for names in names_by_microbatch[1:]):
                    raise ValueError('QSA layer names differ between microbatches')
                for rows in (heads, vision):
                    if sorted(row['microbatch_index'] for row in rows) != list(range(ga)):
                        raise ValueError('head/vision per-microbatch coverage mismatch')
                counts['files'] += 1
                for row in qsa:
                    counts['qsa_rows'] += 1
                    counts['backend_' + str(row.get('main_attention_backend'))] += 1
                    counts['selection_' + str(row.get('selection_type'))] += 1
                    proxy = qsa_proxy(row['valid_lengths'], ratio, budget, mtp=row['mtp'])
                    fields = {'indexer_tokens': 'useful_main_queries',
                              'candidate_block_pairs': 'useful_candidate_block_pairs_from_lengths',
                              'selected_block_pairs': 'kl_selected_block_pairs',
                              'teacher_token_pairs': 'kl_teacher_token_pairs',
                              'attention_pairs': 'useful_main_visible_token_pairs'}
                    for expected, observed in fields.items():
                        if proxy[expected] != row[observed]:
                            counts['mismatch_' + expected] += 1
                            if len(mismatches) < 10:
                                mismatches.append({'rank': rank, 'step': step, 'layer': row['name'],
                                                   'field': expected, 'proxy': proxy[expected],
                                                   'runtime': row[observed]})
                for row in heads:
                    counts['heads'] += 1
                    if row['main_logits']['shape'] != [seqlen, 1, vocab] or row['mtp_logits']['shape'] != [seqlen, 1, vocab]:
                        counts['head_shape_mismatch'] += 1
                for row in vision:
                    counts['vision'] += 1
                    patches = sum(t * h * w for t, h, w in row['grid_thw'])
                    if row['input_shape'][0] != patches or row['output_shape'][0] * merge != patches:
                        counts['vision_shape_mismatch'] += 1
    return {'window': [first, last], 'counts': dict(counts), 'mismatches_first': mismatches,
            'model_sha256': hashlib.sha256(model_bytes).hexdigest(), 'input_sha256': hashes,
            'limitations': ['runtime useful geometry partly derives from valid lengths and selected blocks',
                            'observed dense-core hook and shapes do not validate executed backward FLOPs',
                            'not an end-to-end MFU or GPU instruction counter']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node-training', type=Path, action='append', required=True)
    p.add_argument('--model-config', type=Path, required=True)
    p.add_argument('--first', type=int, required=True); p.add_argument('--last', type=int, required=True)
    p.add_argument('--ga', type=int, required=True); p.add_argument('--seqlen', type=int, required=True)
    p.add_argument('--ranks-per-node', type=int, default=8)
    a = p.parse_args()
    result = verify(a.node_training, a.model_config, a.first, a.last, a.ga, a.ranks_per_node, a.seqlen)
    print(json.dumps(result, indent=2, allow_nan=False))
    if any('mismatch' in name and count for name, count in result['counts'].items()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
