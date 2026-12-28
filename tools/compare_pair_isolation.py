"""First-step document isolation check for a pair lane and its perturbed repeat."""
import argparse
import json
from pathlib import Path

import torch
try:
    from compare_pair_pack_capture import _numeric
    from compare_initial_weights_bitwise import compare_initial
except ModuleNotFoundError:
    from tools.compare_pair_pack_capture import _numeric
    from tools.compare_initial_weights_bitwise import compare_initial


def compare(reference, perturbed, *, world_size, atol, rtol, verify_weights=False):
    results = []
    if verify_weights:
        weight_result = compare_initial(Path(reference), Path(perturbed), steps=3,
                                        expected_tensors=640, expected_elements=9409813744)
        if weight_result['status'] != 'PASS':
            raise ValueError('isolation initial weights are not bitwise identical')
    for rank in range(world_size):
        for root in (reference, perturbed):
            if not (Path(root)/f'pack-rank-{rank:05d}'/'complete.txt').is_file():
                raise ValueError('incomplete isolation capture')
        for slot in range(4):
            name = f'step-001-slot-{slot:02d}.pt'
            a, b = (torch.load(Path(root)/f'pack-rank-{rank:05d}'/name, map_location='cpu', weights_only=True)
                    for root in (reference, perturbed))
            for key in ('labels', 'loss_mask', 'positions', 'image_grid'):
                if not torch.equal(a[key], b[key]):
                    raise ValueError(f'isolation changed {key} on rank {rank} slot {slot}')
            for key in ('segment_lengths', 'logical_segment_lengths'):
                if a[key] != b[key]:
                    raise ValueError(f'isolation changed {key} on rank {rank} slot {slot}')
            changed = (a['input_ids'] != b['input_ids']).nonzero()
            if slot % 2 == 0:
                logical = a['logical_segment_lengths'] or a['segment_lengths']
                if changed.shape != (1, 2) or int(changed[0, 0]) != 0 or int(changed[0, 1]) >= logical[0]:
                    raise ValueError(f'isolation must change exactly one token in the first document: rank {rank} slot {slot}')
                pos = int(changed[0, 1])
                if not (10 < int(a['input_ids'][0, pos]) < 200000 and int(b['input_ids'][0, pos]) in (1, 2)):
                    raise ValueError('isolation changed a special or unexpected token')
                begin = a['segment_lengths'][0]
            else:
                if changed.numel():
                    raise ValueError(f'isolation changed the other original pack: rank {rank} slot {slot}')
                begin = 0
            av, bv = a['vision'], b['vision']
            if not isinstance(av, list) or not isinstance(bv, list) or not av or len(av) != len(bv):
                raise ValueError('missing vision embeddings')
            values = [_numeric('unaffected_ce_rows', a['ce_rows'][:, begin:], b['ce_rows'][:, begin:], atol, rtol)]
            values.extend(_numeric(f'vision-{i}', x, y, atol, rtol) for i, (x, y) in enumerate(zip(av, bv, strict=True)))
            if values[0]['count'] == 0:
                raise ValueError('isolation has no unaffected token rows')
            results.append({'rank': rank, 'slot': slot, 'values': values})
    return {'status': 'PASS' if all(not v['violations'] for row in results for v in row['values']) else 'MISMATCH',
            'scope': 'first optimizer update only; one first-document text token perturbed per pair', 'packs': results}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path); p.add_argument('perturbed', type=Path)
    p.add_argument('--world-size', type=int, default=8); p.add_argument('--atol', type=float, required=True)
    p.add_argument('--rtol', type=float, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.world_size != 8 or any(not torch.isfinite(torch.tensor(x)) or x < 0 for x in (a.atol,a.rtol)):
        raise ValueError('requires DP8 and finite nonnegative tolerances')
    reference_attempt, perturb_attempt = a.reference.parent, a.perturbed.parent
    for root in (reference_attempt, perturb_attempt):
        if (root/'exit').read_text().strip() != '0':
            raise ValueError('isolation run did not exit successfully')
    if json.loads((reference_attempt/'integrity.json').read_text())['status'] != 'PASS':
        raise ValueError('reference training integrity did not pass')
    configs = [json.loads((root/'run'/'run_config.json').read_text()) for root in (reference_attempt, perturb_attempt)]
    for key in ('settings', 'code_sha256', 'megatron_revision', 'packages', 'world_size', 'gradient_accumulation'):
        if configs[0].get(key) != configs[1].get(key):
            raise ValueError(f'isolation provenance mismatch: {key}')
    if not configs[0]['settings']['train'].get('pair_fixed_packs'):
        raise ValueError('isolation reference must use paired packs')
    for rank in range(8):
        trace = perturb_attempt/'run'/'trace'/f'dp_rank_{rank:05d}.jsonl'
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        if len(rows) != 12 or any(row.get('pair_isolation_perturbation') is not True for row in rows):
            raise ValueError('isolation perturbation was not marked on every logical pack trace')
    result = compare(a.reference, a.perturbed, world_size=a.world_size, atol=a.atol, rtol=a.rtol,
                     verify_weights=True)
    with a.out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result['status'])
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
