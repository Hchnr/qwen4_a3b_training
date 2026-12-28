"""Measure per-tensor vision shard differences without declaring a tolerance pass."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

try:
    from compare_full_model_parity import _DTYPES, _float, _master
except ModuleNotFoundError:
    from tools.compare_full_model_parity import _DTYPES, _float, _master


def _load_manifest(root, rank, stage):
    directory = Path(root) / f'rank-{rank:05d}'
    data = json.loads((directory / f'{stage}.json').read_text())
    if data['stage'] != stage or data['rank'] != rank or Path(data['binary']).name != data['binary']:
        raise ValueError('invalid manifest')
    entries = {x['name']: x for x in data['entries'] if x['name'].startswith('vision_model.')}
    if len(entries) != sum(x['name'].startswith('vision_model.') for x in data['entries']):
        raise ValueError('duplicate vision tensor')
    return directory / data['binary'], entries


def _array(path, entry):
    dtype, size = _DTYPES[entry['dtype']]
    if entry['nbytes'] != entry['numel'] * size:
        raise ValueError('tensor length mismatch')
    with path.open('rb') as stream:
        stream.seek(entry['offset'])
        raw = stream.read(entry['nbytes'])
    if len(raw) != entry['nbytes'] or hashlib.sha256(raw).hexdigest() != entry['sha256']:
        raise ValueError(f'vision tensor checksum mismatch: {entry["name"]}')
    return np.frombuffer(raw, dtype=dtype)


def summarize(reference, candidate, *, steps=2, world_size=8):
    if steps != 2:
        raise ValueError('this diagnostic is explicitly scoped to the first two updates')
    results = []
    for step in range(1, steps+1):
        for kind in ('grad', 'weights', 'optimizer'):
            stage = f'step-{step:03d}-{kind}'
            accum = defaultdict(lambda: {'elements': 0, 'different': 0, 'max_abs': 0., 'sum_sq': 0., 'base_sq': 0., 'candidate_sq': 0.})
            for rank in range(world_size):
                a, b = (_load_manifest(root, rank, stage) for root in (reference, candidate))
                if a[1].keys() != b[1].keys() or not a[1]:
                    raise ValueError('vision inventories differ or are empty')
                if kind == 'optimizer':
                    wa, wb = (_load_manifest(root, rank, f'step-{step:03d}-weights') for root in (reference, candidate))
                for name in sorted(a[1]):
                    ea, eb = a[1][name], b[1][name]
                    if any(ea[k] != eb[k] for k in ('dtype', 'shape', 'global_shape', 'global_offset', 'numel')):
                        raise ValueError(f'shard metadata differs: {name}')
                    xa, xb = _array(a[0], ea), _array(b[0], eb)
                    if name.endswith('::master_param') and ea['dtype'] == 'torch.int16':
                        param = name.removesuffix('::master_param')
                        xa = _master(_array(wa[0], wa[1][param]), xa)
                        xb = _master(_array(wb[0], wb[1][param]), xb)
                    else:
                        xa, xb = _float(xa, ea['dtype']), _float(xb, ea['dtype'])
                    if not np.isfinite(xa).all() or not np.isfinite(xb).all():
                        raise ValueError(f'nonfinite {name}')
                    delta = xa - xb
                    value = accum[name]
                    value['elements'] += xa.size
                    value['different'] += int(np.count_nonzero(delta))
                    if xa.size:
                        value['max_abs'] = max(value['max_abs'], float(np.abs(delta).max()))
                    value['sum_sq'] += float(np.dot(delta, delta))
                    value['base_sq'] += float(np.dot(xa, xa))
                    value['candidate_sq'] += float(np.dot(xb, xb))
            for name, data in sorted(accum.items()):
                denominator = math.sqrt(data['base_sq'])
                data.update(name=name, step=step, stage=kind,
                            relative_l2=(math.sqrt(data['sum_sq']) / denominator if denominator else
                                         (0. if not data['sum_sq'] else None)),
                            reference_l2=denominator, candidate_l2=math.sqrt(data['candidate_sq']))
                results.append(data)
    return {'scope': 'first two updates, all vision tensors and DP8 shards; no tolerance decision', 'tensors': results}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path); p.add_argument('candidate', type=Path); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = summarize(a.reference, a.candidate)
    with a.out.open('x') as f: json.dump(result, f, indent=2, allow_nan=False)
    print('VISION DRIFT REPORT WRITTEN', flush=True)


if __name__ == '__main__':
    main()
