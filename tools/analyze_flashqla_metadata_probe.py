"""Summarize the opt-in metadata probe by actual rank and optimizer step."""
import argparse
from collections import Counter
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('path', type=Path)
p.add_argument('--ranks', type=int, default=8)
p.add_argument('--steps', type=int, default=2)
a = p.parse_args()
rows = []
for rank in range(a.ranks):
    path = a.path / f'rank-{rank}.jsonl'
    with path.open() as stream:
        seen = set()
        for line in stream:
            data = json.loads(line)
            assert data['rank'] == rank and data['step'] not in seen
            seen.add(data['step'])
            batches = data['microbatches']
            assert len(batches) == 4
            assert not data['unmatched_gdn'] and not data['unmatched_cache']
            assert all(b['expected_offset_objects'] == 1 and b['gdn_forward'] == 24
                       and b['gdn_recompute'] == 24 and b['gdn_unknown'] == 0
                       and b['version_mismatch'] == 0 for b in batches), (rank, data['step'])
            calls, times = Counter(), Counter()
            for batch in batches:
                for key, entry in batch['cache'].items():
                    if not isinstance(entry, dict):
                        raise AssertionError((rank, data['step'], key, entry))
                    calls[key] += entry['calls']
                    times[key] += entry['cpu_wall_ns']
            assert dict(calls) == data['cache_call_totals']
            rows.append({'rank': rank, 'step': data['step'], 'calls': dict(calls),
                         'cpu_wall_ns': dict(times), 'microbatches': len(batches),
                         'prepared_seen': sum(b['prepared_seen'] for b in batches)})
        assert seen == set(range(1, a.steps + 1)), (rank, sorted(seen))
print(json.dumps({'status': 'PASS', 'steps': a.steps, 'ranks': a.ranks, 'rows': rows,
                  'note': 'CPU wall time includes diagnostic instrumentation and GPU synchronization; not a throughput benchmark.'}, indent=2))
