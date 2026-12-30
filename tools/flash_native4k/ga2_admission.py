#!/usr/bin/env python3
"""Source-bound 4K GA1/GA2 data gate, 60 updates each. Never launches training."""
import argparse
import json
from pathlib import Path

from native4k_admission import load_node, read_rank, verify_source

FINGERPRINTS = {
    'ga1': '5f82e1f9e7b836287576ef53f2d62dd5c6c82e3d254f0e1fbcae08a041802a7d',
    'ga2': '55957cd38fb5a31d0709038c9d27306fd5185b136ca76780e5571f86209ffa02',
}


def check(audit, target, source_sha, node_shas):
    verify_source(audit, target, source_sha)
    phases = {}
    for phase, ga in (('ga1', 1), ('ga2', 2)):
        roots = [load_node(audit, phase, node, node_shas[phase][node]) for node in (0, 1)]
        ranks = [read_rank(roots[rank // 8], 'candidate', rank, geometry=(4096, ga),
                           fingerprint=FINGERPRINTS[phase], exact_steps=60) for rank in range(16)]
        for step in range(60):
            expected = [0] * 15
            for _, updates, _ in ranks:
                for pack in updates[step]['packs']:
                    for index, value in enumerate([pack['ce'], pack['mtp'], *pack['qsa']]):
                        if type(value) is not int or value < 0:
                            raise ValueError(f'{phase}: invalid denominator')
                        expected[index] += value
            if expected[0] <= 0 or any(rank[1][step]['global_counts'] != expected for rank in ranks):
                raise ValueError(f'{phase} step{step + 1}: global denominator mismatch')
        phases[phase] = ranks

    for rank in range(16):
        packs = [[pack for update in phases[phase][rank][1] for pack in update['packs']]
                 for phase in ('ga1', 'ga2')]
        if len(packs[0]) != 60 or len(packs[1]) != 120 or packs[0] != packs[1][:60]:
            raise ValueError(f'rank{rank}: 4K GA1/GA2 common pack stream differs')
    return {'status': 'PASS', 'world_size': 16, 'sequence_length': 4096,
            'ga1_updates': 60, 'ga2_updates': 60, 'ga2_packs': 1920,
            'compared_common_packs_per_rank': 60,
            'scope': 'source-bound real-data packs, common prefix and loss denominators',
            'gradient_equivalence': 'NOT_TESTED', 'gpu_memory': 'NOT_TESTED',
            'training_authorization': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--target-root', type=Path, required=True)
    parser.add_argument('--source-sha256', required=True)
    for phase in ('ga1', 'ga2'):
        for node in (0, 1):
            parser.add_argument(f'--{phase}-node{node}-sha256', required=True)
    args = parser.parse_args()
    shas = {phase: [getattr(args, f'{phase}_node{node}_sha256') for node in (0, 1)]
            for phase in ('ga1', 'ga2')}
    print(json.dumps(check(args.audit_root, args.target_root, args.source_sha256, shas), sort_keys=True))


if __name__ == '__main__':
    main()
