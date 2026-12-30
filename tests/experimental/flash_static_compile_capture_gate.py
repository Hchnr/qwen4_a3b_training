"""Assess whether synchronized synthetic captures reproduce uninstrumented b01."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from flash_qsa_dtype_compare import bitwise_equal, compare_rank, compare_tensor_dicts


def load_capture(directory, rank):
    report = json.loads((directory / f'rank-{rank}.json').read_text())
    meta = report.get('capture')
    if not isinstance(meta, dict) or meta.get('file') != f'rank-{rank}-capture.pt':
        raise ValueError('missing or unsafe capture metadata')
    path = directory / meta['file']
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != meta.get('sha256'):
        raise ValueError('capture SHA mismatch')
    capture = torch.load(path, map_location='cpu', weights_only=True)
    if (not isinstance(capture, dict) or set(capture) != {'values', 'order', 'grad_enabled'}
            or not isinstance(capture['values'], dict) or not isinstance(capture['order'], list)
            or not isinstance(capture['grad_enabled'], dict)
            or len(set(capture['order'])) != len(capture['order'])
            or set(capture['order']) != set(capture['values'])
            or set(capture['order']) != set(capture['grad_enabled'])
            or any(type(value) is not bool for value in capture['grad_enabled'].values())
            or capture['order'] != meta.get('names') or capture['grad_enabled'] != meta.get('grad_enabled')):
        raise ValueError('invalid capture structure')
    return capture


def compare_capture(a, b):
    if a['order'] != b['order']:
        return {'order_equal': False, 'first_difference': None, 'rows': []}
    rows = []
    for name in a['order']:
        x, y = a['values'][name], b['values'][name]
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            raise ValueError('capture contains a non-tensor')
        same_shape_dtype = x.shape == y.shape and x.dtype == y.dtype
        same = same_shape_dtype and bitwise_equal(x, y)
        row = {'name': name, 'shape_dtype_equal': same_shape_dtype, 'bitwise_equal': same,
               'grad_enabled_equal': a['grad_enabled'][name] == b['grad_enabled'][name]}
        if same_shape_dtype and not same and x.numel():
            xx, yy = x.to(torch.float64), y.to(torch.float64)
            finite = torch.isfinite(xx) & torch.isfinite(yy)
            row['different_elements'] = int((x != y).sum())
            row['nonfinite_elements'] = int((~finite).sum())
            row['max_abs'] = float((xx[finite] - yy[finite]).abs().max()) if finite.any() else None
        rows.append(row)
    return {'order_equal': True, 'first_difference': next((r['name'] for r in rows
                                                           if not r['bitwise_equal'] or not r['grad_enabled_equal']), None),
            'rows': rows}


def reproduction_rank(reference, candidate, rank):
    a = json.loads((reference / f'rank-{rank}.json').read_text())
    b = json.loads((candidate / f'rank-{rank}.json').read_text())
    fields = ('weights_sha256', 'inputs_sha256', 'torch_tf32_matmul', 'torch_float32_matmul_precision',
              'tf32_env', 'qsa_dense_implicit', 'qsa', 'loss', 'gradient_tensors', 'sharded_parameters')
    metadata = {name: a[name] == b[name] for name in fields}
    # The isolated bundles use different directory names. Compare module
    # identities and bytes, never exact absolute snapshot paths.
    metadata['module_hashes'] = ({k: v['sha256'] for k, v in a['module_hashes'].items()} ==
                                 {k: v['sha256'] for k, v in b['module_hashes'].items()})
    mismatches = {}
    for suffix in ('gradients', 'loss-tensors'):
        aa = torch.load(reference / f'rank-{rank}-{suffix}.pt', map_location='cpu', weights_only=True)
        bb = torch.load(candidate / f'rank-{rank}-{suffix}.pt', map_location='cpu', weights_only=True)
        mismatches[suffix] = compare_tensor_dicts(aa, bb)
    return {'rank': rank, 'metadata_equal': metadata, 'tensor_mismatches': mismatches,
            'pass': all(metadata.values()) and all(not rows for rows in mismatches.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_root', type=Path)
    parser.add_argument('reference_root', type=Path, help='original uninstrumented b01 four arms')
    args = parser.parse_args()
    arms = ('a1', 'a2', 'b1', 'b2')
    repeats = [compare_rank(args.capture_root / a, args.capture_root / b, rank)
               for a, b in (('a1', 'a2'), ('b1', 'b2')) for rank in (0, 1)]
    reproduction = [dict(arm=arm, **reproduction_rank(args.reference_root / arm, args.capture_root / arm, rank))
                    for arm in arms for rank in (0, 1)]
    snapshots = [dict(rank=rank, **compare_capture(load_capture(args.capture_root / 'a1', rank),
                                                   load_capture(args.capture_root / 'b1', rank)))
                 for rank in (0, 1)]
    repeat_ok = all(row['pass'] for row in repeats)
    reproduction_ok = all(row['pass'] for row in reproduction)
    report = {'repeat_pass': repeat_ok, 'uninstrumented_reproduction_pass': reproduction_ok,
              'eligible_for_limited_snapshot_comparison': repeat_ok and reproduction_ok,
              'repeats': repeats, 'reproduction': reproduction, 'snapshots': snapshots,
              'scope': 'synchronizing synthetic 2K BF16 MFSDP2 EP1/DP2 diagnostic',
              'limitations': ['snapshot order is observer order, not complete kernel execution order',
                              'even reproduced outputs do not prove identical scheduling',
                              'not optimizer, checkpoint, full model, throughput or MFU']}
    print(json.dumps(report, indent=2, allow_nan=False))
    if not repeat_ok or not reproduction_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
