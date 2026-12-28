"""Compare every captured original pack's inputs, CE rows and vision outputs."""
import argparse
import json
import math
from pathlib import Path

import torch


def _numeric(name, a, b, atol, rtol):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"{name}: shape, dtype or tensor type mismatch")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError(f"{name}: nonfinite value")
    if not a.numel():
        return dict(name=name, count=0, differences=0, violations=0, max_abs=0.0)
    aa, bb = a.double(), b.double()
    delta = (aa - bb).abs()
    return dict(name=name, count=a.numel(), differences=int(torch.count_nonzero(a != b)),
                violations=int(torch.count_nonzero(delta > atol + rtol * aa.abs())),
                max_abs=float(delta.max()))


def compare(reference, candidate, *, steps, world_size, atol, rtol):
    if not 1 <= steps <= 3 or world_size < 1 or any(not math.isfinite(x) or x < 0 for x in (atol, rtol)):
        raise ValueError("expected 1–3 steps and explicit finite nonnegative tolerances")
    expected = {f"step-{step:03d}-slot-{slot:02d}.pt" for step in range(1, steps+1) for slot in range(4)}
    fields = {'input_ids', 'labels', 'loss_mask', 'positions', 'image_grid', 'segment_lengths',
              'logical_segment_lengths', 'ce_rows', 'vision'}
    results = []
    for rank in range(world_size):
        dirs = [Path(root) / f"pack-rank-{rank:05d}" for root in (reference, candidate)]
        for d in dirs:
            if not (d/'complete.txt').is_file() or {p.name for p in d.glob('*.pt')} != expected:
                raise ValueError(f"incomplete or unexpected pack capture: {d}")
        for name in sorted(expected):
            a, b = (torch.load(d/name, map_location='cpu', weights_only=True) for d in dirs)
            if set(a) != fields or set(b) != fields:
                raise ValueError(f"unexpected capture fields: rank {rank} {name}")
            for key in ('input_ids', 'labels', 'loss_mask', 'positions', 'image_grid'):
                if (not isinstance(a[key], torch.Tensor) or not isinstance(b[key], torch.Tensor)
                        or a[key].dtype != b[key].dtype or a[key].shape != b[key].shape
                        or not torch.equal(a[key], b[key])):
                    raise ValueError(f"original inputs differ: rank {rank} {name} {key}")
            if any(a[k] != b[k] for k in ('segment_lengths', 'logical_segment_lengths')):
                raise ValueError(f"THD boundaries differ: rank {rank} {name}")
            if (a['input_ids'].ndim != 2 or a['input_ids'].shape[0] != 1
                    or a['ce_rows'].shape != a['input_ids'].shape or a['labels'].shape != a['input_ids'].shape
                    or a['loss_mask'].shape != a['input_ids'].shape or not a['segment_lengths']
                    or sum(a['segment_lengths']) != a['input_ids'].shape[1]):
                raise ValueError(f"invalid complete pack geometry: rank {rank} {name}")
            if not isinstance(a['vision'], list) or not isinstance(b['vision'], list) or len(a['vision']) != len(b['vision']) or not a['vision']:
                raise ValueError(f"missing native vision output: rank {rank} {name}")
            if a['image_grid'].numel() == 0 or not isinstance(a['vision'][0], torch.Tensor) or not a['vision'][0].numel():
                raise ValueError(f"missing visual work: rank {rank} {name}")
            values = [_numeric('ce_rows', a['ce_rows'], b['ce_rows'], atol, rtol)]
            values.extend(_numeric(f'vision-{i}', av, bv, atol, rtol)
                          for i, (av, bv) in enumerate(zip(a['vision'], b['vision'], strict=True)))
            results.append(dict(rank=rank, pack=name, values=values))
    return {'status': 'PASS' if all(not value['violations'] for row in results for value in row['values']) else 'MISMATCH',
            'steps': steps, 'world_size': world_size, 'original_pack_slots': 4, 'atol': atol, 'rtol': rtol,
            'packs': results}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path); p.add_argument('candidate', type=Path)
    p.add_argument('--steps', type=int, required=True); p.add_argument('--world-size', type=int, default=8)
    p.add_argument('--atol', type=float, required=True); p.add_argument('--rtol', type=float, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = compare(a.reference, a.candidate, steps=a.steps, world_size=a.world_size, atol=a.atol, rtol=a.rtol)
    with a.out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result['status'], flush=True)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
