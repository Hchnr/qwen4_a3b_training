"""Compare fixed-pack allocator runs, refusing mismatched provenance."""
import json
from pathlib import Path
import sys

FIELDS = ('code_sha256', 'config_sha256', 'config_settings', 'package_versions',
          'megatron_revision', 'train_iters', 'ga', 'dp', 'gbs', 'pack', 'timed_steps',
          'input_fp_sha256', 'per_rank_input_sha256', 'pack_fingerprints', 'initial_probes')


def compare(off, on):
    for field in FIELDS:
        if off[field] != on[field]:
            raise ValueError(f'pair mismatch: {field}')
    if off['train_iters'] != 24 or off['timed_steps'] != list(range(5, 25)):
        raise ValueError('not the intended 24-step measurement')
    if any(x['skipped'] or x['nonfinite'] or x['native_updates'] != 24 for x in (off, on)):
        raise ValueError('training integrity failed')
    results = []
    for x in (off, on):
        u = x['useful']
        results.append({'label': x['label'], 'useful_mfu_percent': u['useful_mfu_percent'],
                        'seconds_per_step': u['timed_seconds_sum'] / 20,
                        'per_rank_memory': x['per_rank_memory']})
    return {'scope': 'matched 24-step allocator diagnostic; not numerical acceptance', 'lanes': results,
            'time_cost_pct': (results[1]['seconds_per_step']/results[0]['seconds_per_step']-1)*100}


if __name__ == '__main__':
    a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(compare(a, b), indent=2, allow_nan=False))
