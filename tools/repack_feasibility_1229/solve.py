#!/usr/bin/env python3
"""Offline assignment of trace-recorded full samples, not a training implementation."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

BASE = Path('/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe')
TRACE = BASE / 'master-profile-16128-core24-attn8-headag-rank06-1229a-capture/trace-owners'
CAPACITY = 16128
N_PACKS = 32

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iteration', type=int, default=5)
    parser.add_argument('--limit', type=float, default=50)
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('result-step5.json'))
    a = parser.parse_args()
    rows, files = [], sorted(TRACE.glob('*.jsonl'))
    assert len(files) == 8
    for p in files:
        for line in p.open():
            row = json.loads(line)
            if row['iteration'] == a.iteration:
                rows.append(row)
    assert len(rows) == N_PACKS
    by_type = collections.defaultdict(list)
    input_ids = set()
    original = [[] for _ in range(4)]
    for row in rows:
        assert sum(x['sequence_length'] for x in row['samples']) == row['sequence_length']
        assert [g for s in row['samples'] for g in s['grid']] == row['grid']
        total_patch = sum(math.prod(g) for g in row['grid'])
        original[row['execution_microbatch']].append(total_patch)
        for local_index, sample in enumerate(row['samples']):
            identity = (row['rank'], row['global_id'], local_index)
            assert identity not in input_ids
            input_ids.add(identity)
            patches = sum(math.prod(g) for g in sample['grid'])
            length = sample['sequence_length']
            assert 0 < length <= 2048
            typ = (length, patches)
            by_type[typ].append({
                'identity': identity, 'source': sample['source'], 'sample_global_id': sample['global_id'],
                'input_ids_hash': sample['input_ids_hash'], 'labels_hash': sample['labels_hash'],
                'mask_hash': sample['mask_hash'], 'pixels_hash': sample['pixels_hash'],
                'grid': sample['grid'], 'sequence_length': length, 'patches': patches,
            })
    types = sorted(by_type)
    # Integer x[type, pack], plus a single maximum-patches variable.
    n = len(types) * N_PACKS
    M = n
    A = lil_matrix((len(types) + 3 * N_PACKS, n + 1), dtype=float)
    lb = np.full(A.shape[0], -np.inf)
    ub = np.full(A.shape[0], np.inf)
    for t, (length, patches) in enumerate(types):
        for j in range(N_PACKS):
            v = t * N_PACKS + j
            A[t, v] = 1
            A[len(types) + j, v] = length
            A[len(types) + N_PACKS + j, v] = 1
            A[len(types) + 2 * N_PACKS + j, v] = patches
        lb[t] = ub[t] = len(by_type[(length, patches)])
    for j in range(N_PACKS):
        ub[len(types) + j] = CAPACITY
        # Since 628 samples across 32 packs, restricting to 19/20 gives an
        # easily testable balanced witness; feasibility is not guaranteed.
        lb[len(types) + N_PACKS + j] = 19
        ub[len(types) + N_PACKS + j] = 20
        A[len(types) + 2 * N_PACKS + j, M] = -1
        ub[len(types) + 2 * N_PACKS + j] = 0
    c = np.zeros(n + 1); c[M] = 1
    integrality = np.ones(n + 1, dtype=int); integrality[M] = 0
    options = {'time_limit': a.limit, 'mip_rel_gap': 0.001}
    result = milp(c, integrality=integrality, bounds=Bounds(np.zeros(n+1), np.full(n+1, np.inf)),
                  constraints=LinearConstraint(A.tocsr(), lb, ub), options=options)
    output = {
        'iteration': a.iteration, 'input_files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'samples': len(input_ids), 'solver_status': result.status, 'solver_message': result.message,
        'mip_gap': getattr(result, 'mip_gap', None), 'objective_bound': getattr(result, 'mip_dual_bound', None),
        'baseline_microbatch_max_patches': [max(x) for x in original],
        'baseline_microbatch_min_patches': [min(x) for x in original],
        'limitations': 'Trace metadata feasibility only; does not materialize tensors or prove model/numerical equivalence.',
    }
    if result.x is not None:
        x = np.rint(result.x[:n]).astype(int).reshape(len(types), N_PACKS)
        assert (x >= 0).all()
        bins = [[] for _ in range(N_PACKS)]
        for t, typ in enumerate(types):
            samples = list(by_type[typ]); offset = 0
            for j in range(N_PACKS):
                bins[j].extend(samples[offset:offset+x[t,j]]); offset += x[t,j]
            assert offset == len(samples)
        seen = set()
        for b in bins:
            for item in b:
                identity = tuple(item['identity']); assert identity not in seen; seen.add(identity)
            assert sum(item['sequence_length'] for item in b) <= CAPACITY
            assert 19 <= len(b) <= 20
        assert seen == input_ids
        # Sort bins by cost to minimize sum of GA synchronous maxima for this witness.
        bins.sort(key=lambda b: sum(item['patches'] for item in b))
        patches = [sum(item['patches'] for item in b) for b in bins]
        output['candidate_microbatch_max_patches'] = [max(patches[i:i+8]) for i in range(0,32,8)]
        output['candidate_microbatch_min_patches'] = [min(patches[i:i+8]) for i in range(0,32,8)]
        output['candidate_max_sequence_tokens'] = max(sum(item['sequence_length'] for item in b) for b in bins)
        output['candidate_total_sequence_tokens'] = sum(sum(item['sequence_length'] for item in b) for b in bins)
        output['candidate_total_patches'] = sum(patches)
        output['candidate_bins'] = [{'tokens':sum(s['sequence_length'] for s in b), 'patches':patches[i],
                                     'samples':b} for i,b in enumerate(bins)]
        assert output['candidate_total_patches'] == sum(sum(x) for x in original)
    a.out.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ('candidate_bins','input_files')}, indent=2))

if __name__ == '__main__': main()
