"""Audit completed local 3K trace/router records without exposing samples."""
import argparse
import json
import math
from pathlib import Path


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def audit(root, ranks, last):
    root = Path(root)
    summary = {'ranks': len(ranks), 'steps': last, 'trace_rows': 0, 'router_layers': 0,
               'nonfinite': 0, 'optimizer_mismatch': 0, 'router_mismatch': 0,
               'peak_allocated_bytes': 0, 'peak_reserved_bytes': 0}
    for rank in ranks:
        path = f'dp_rank_{rank:05d}.jsonl'
        traces = rows(root / 'trace' / path)
        by_step = {i: [] for i in range(1, last+1)}
        for row in traces:
            step = row.get('iteration')
            if step not in by_step or row.get('rank') != rank:
                raise ValueError('unexpected trace rank or step')
            by_step[step].append(row)
            for key in ('loss', 'grad_norm', 'local_loss_sum', 'mtp_loss_sum'):
                v = row.get(key)
                if type(v) not in (float, int) or not math.isfinite(v): summary['nonfinite'] += 1
            for v in row.get('qsa_loss_sums', []):
                if type(v) not in (float, int) or not math.isfinite(v): summary['nonfinite'] += 1
            if row.get('optimizer_step') != step: summary['optimizer_mismatch'] += 1
            for key, dst in (('cuda_peak_allocated', 'peak_allocated_bytes'), ('cuda_peak_reserved', 'peak_reserved_bytes')):
                val = row.get(key)
                if type(val) is int: summary[dst] = max(summary[dst], val)
        if any(len(v) != 2 for v in by_step.values()): raise ValueError('missing or extra microbatch trace')
        summary['trace_rows'] += len(traces)
        routed = rows(root / 'router_metrics' / path)
        if {r.get('iteration') for r in routed} != set(by_step) or len(routed) != last:
            raise ValueError('router step coverage differs')
        for event in routed:
            if event.get('rank') != rank or len(event.get('layers', [])) != 49:
                raise ValueError('router rank/layer coverage differs')
            for layer in event['layers']:
                if (layer.get('topk') != 10 or layer.get('omitted_assignments') != 0
                    or layer.get('expected_assignments') != layer.get('actual_assignments')
                    or layer.get('invalid_token_rows') != 0): summary['router_mismatch'] += 1
                summary['router_layers'] += 1
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--training',required=True); p.add_argument('--rank-start',type=int,required=True)
    p.add_argument('--rank-end',type=int,required=True); p.add_argument('--steps',type=int,default=60)
    a=p.parse_args()
    if not (0<=a.rank_start<a.rank_end<=16 and 1<=a.steps<=60): raise ValueError('invalid scope')
    print(json.dumps(audit(a.training,list(range(a.rank_start,a.rank_end)),a.steps),sort_keys=True))

if __name__=='__main__': main()
