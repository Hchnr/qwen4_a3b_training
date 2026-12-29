#!/usr/bin/env python3
"""Compare two recorded runs without inferring a numerical-drift cause.

Trace files are read from two rank/node snapshots, not a running process. Input
hashes and routed expert histograms are partial evidence: histograms do not
show per-token route identity and loss equality does not prove gradient equality.
On step 1 only, the recorded gradient norm precedes the first optimizer update
for the pinned Megatron wrapper; subsequent steps follow previous updates.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

INPUT_FIELDS = ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash', 'grid',
                'sequence_length', 'physical_sequence_length', 'supervised_tokens',
                'mtp_loss_tokens', 'segment_lengths')
SAMPLE_FIELDS = ('source', 'key', 'chunk', 'input_ids_hash', 'labels_hash',
                 'mask_hash', 'pixels_hash', 'grid', 'sequence_length', 'supervised_tokens')


def _read(path, hashes):
    data = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(data).hexdigest()
    return [json.loads(line) for line in data.splitlines() if line]


def _summary(items):
    if not items:
        raise ValueError('empty observations')
    absdiff = [abs(a - b) for a, b in items]
    relative = sorted(abs(a - b) / max(abs(a), 1e-30) for a, b in items)
    if not all(math.isfinite(a) and math.isfinite(b) for a, b in items):
        raise ValueError('nonfinite numeric observation')
    return {'n': len(items), 'different': sum(a != b for a, b in items),
            'max_absolute': max(absdiff), 'median_relative': statistics.median(relative),
            'p95_relative_nearest': relative[int(.95 * (len(relative) - 1))],
            'max_relative': relative[-1]}


def compare(roots, step, ga, ranks_per_node, n_nodes):
    if len(roots) != 2 or min(step, ga, ranks_per_node, n_nodes) < 1:
        raise ValueError('two roots and positive step/GA/topology required')
    paths, values = {}, {}
    input_mismatches = []
    input_count = 0
    route_tv = []
    route_exact = 0
    norm_pairs = set()
    for node in range(n_nodes):
        for rank in range(node * ranks_per_node, (node + 1) * ranks_per_node):
            traces, routers = [], []
            for root in roots:
                base = root / f'node{node}/training'
                trace = _read(base / f'trace/dp_rank_{rank:05d}.jsonl', paths)
                selected = [r for r in trace if r['iteration'] == step]
                expected = {(step - 1) * ga + i for i in range(ga)}
                if (len(selected) != ga or {r['global_id'] for r in selected} != expected
                        or any(r['rank'] != rank or r['optimizer_step'] != step for r in selected)):
                    raise ValueError(f'trace coverage mismatch for rank {rank}')
                traces.append({r['global_id']: r for r in selected})
                route = _read(base / f'router_metrics/dp_rank_{rank:05d}.jsonl', paths)
                found = [r for r in route if r['iteration'] == step]
                if len(found) != 1 or found[0]['rank'] != rank:
                    raise ValueError(f'router coverage mismatch for rank {rank}')
                names = [entry['layer'] for entry in found[0]['layers']]
                if not names or len(names) != len(set(names)):
                    raise ValueError('empty or duplicate layer inventory')
                routers.append({entry['layer']: entry for entry in found[0]['layers']})
            for gid in sorted(traces[0]):
                a, b = traces[0][gid], traces[1][gid]
                if any(field not in a or field not in b for field in INPUT_FIELDS):
                    raise ValueError('missing input hash/geometry field')
                fields = [field for field in INPUT_FIELDS if a[field] != b[field]]
                left, right = a['samples'], b['samples']
                if len(left) != len(right):
                    fields.append('sample_count')
                else:
                    for u, v in zip(left, right, strict=True):
                        if any(k not in u or k not in v for k in SAMPLE_FIELDS):
                            raise ValueError('missing sample identity field')
                        if any(u[k] != v[k] for k in SAMPLE_FIELDS):
                            fields.append('sample_identity_or_hash')
                            break
                input_count += 1
                if fields:
                    input_mismatches.append({'rank': rank, 'global_id': gid, 'fields': fields})
                for field in ('local_loss_sum', 'mtp_loss_sum', 'loss', 'grad_norm'):
                    if not all(type(r[field]) in (float, int) for r in (a, b)):
                        raise ValueError('missing numeric loss or gradient norm')
                    values.setdefault(field, []).append((a[field], b[field]))
                aq, bq = a['qsa_loss_sums'], b['qsa_loss_sums']
                if not aq or len(aq) != len(bq):
                    raise ValueError('QSA loss count mismatch')
                values.setdefault('qsa_loss_sums', []).extend(zip(aq, bq, strict=True))
                norm_pairs.add((a['grad_norm'], b['grad_norm']))
            if routers[0].keys() != routers[1].keys():
                raise ValueError('router layer inventory mismatch')
            for name in sorted(routers[0]):
                a, b = routers[0][name], routers[1][name]
                ac, bc = a['expert_counts'], b['expert_counts']
                if (len(ac) != len(bc) or not ac or a['actual_assignments'] <= 0
                        or any(type(n) is not int or n < 0 for n in ac + bc)
                        or sum(ac) != a['actual_assignments'] or sum(bc) != b['actual_assignments']
                        or a['actual_assignments'] != b['actual_assignments']
                        or a['actual_assignments'] != a['expected_assignments']
                        or b['actual_assignments'] != b['expected_assignments']
                        or a['omitted_assignments'] != 0 or b['omitted_assignments'] != 0):
                    raise ValueError('invalid or omitted router assignments')
                route_exact += ac == bc
                route_tv.append(sum(abs(x - y) for x, y in zip(ac, bc, strict=True))
                                / (2 * a['actual_assignments']))
    if len(norm_pairs) != 1:
        raise ValueError('global norm was not identical across rank trace records')
    totals = sorted(route_tv)
    return {'step': step, 'world_size': n_nodes * ranks_per_node, 'ga': ga,
            'input_microbatches': input_count, 'input_mismatch_count': len(input_mismatches),
            'input_mismatches_first': input_mismatches[:10],
            'numeric': {field: _summary(items) for field, items in values.items()},
            'global_grad_norm': {'baseline': next(iter(norm_pairs))[0], 'candidate': next(iter(norm_pairs))[1]},
            'router_histogram': {'rank_layers': len(totals), 'exact': route_exact,
                                 'median_tv': statistics.median(totals),
                                 'p95_tv': totals[int(.95 * (len(totals) - 1))], 'max_tv': totals[-1]},
            'input_sha256': paths,
            'limitations': ['expert histograms do not establish per-token routing equality',
                            'forward loss equality does not prove gradient or parameter equality',
                            'gradient norm is computed before this step update but does not localize differences',
                            'step greater than one includes prior optimizer updates',
                            'run-to-run nondeterminism requires an independent A/A control']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True); p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--step', type=int, required=True); p.add_argument('--ga', type=int, required=True)
    p.add_argument('--ranks-per-node', type=int, default=8); p.add_argument('--nodes', type=int, default=2)
    a = p.parse_args()
    result = compare([a.baseline, a.candidate], a.step, a.ga, a.ranks_per_node, a.nodes)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result['input_mismatch_count']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
