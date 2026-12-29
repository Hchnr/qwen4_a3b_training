#!/usr/bin/env python3
"""Read-only, node-local complete-line snapshot for router GA4 step 2--5."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import time

parser = argparse.ArgumentParser()
parser.add_argument('--run', required=True, type=Path)
parser.add_argument('--node', required=True, type=int, choices=(0, 1))
args = parser.parse_args()
run = args.run.resolve(strict=True)
node_dir = run / f'diagnostic-node{args.node}'
local = Path((node_dir / 'local-training-path').read_text().strip()).resolve(strict=True)
control = Path((node_dir / 'local-control-path').read_text().strip()).resolve(strict=True)
if local.parent != Path('/tmp') or not local.name.startswith('flash-no-save-'):
    raise SystemExit('unexpected local training directory')
if control.parent != Path('/tmp') or not control.name.startswith('flash-peer-activity.'):
    raise SystemExit('unexpected local control directory')
root = local / 'training'
items = {}
for rank in range(args.node * 8, args.node * 8 + 8):
    for name in ('trace', 'router_metrics'):
        p = root / name / f'dp_rank_{rank:05d}.jsonl'
        data = p.read_bytes()
        items[f'training/{name}/{p.name}'] = data[:data.rfind(b'\n') + 1]
    for iteration in range(2, 6):
        files = list((root / 'flash_mfu_runtime' / f'iter_{iteration:07d}').glob(f'rank_{rank:05d}_*.json'))
        if len(files) != 1:
            raise ValueError(f'expected one runtime record, got {len(files)} for rank {rank} step {iteration}')
        p = files[0]
        data = p.read_bytes()
        record = json.loads(data)  # Refuse partially written audit records.
        if (record.get('rank'), record.get('iteration'), record.get('world_size'),
                record.get('gradient_accumulation')) != (rank, iteration, 16, 4):
            raise ValueError('runtime record identity differs')
        items[f'training/flash_mfu_runtime/iter_{iteration:07d}/{p.name}'] = data
data = (control / 'train.log').read_bytes()
items['train.log'] = data[:data.rfind(b'\n') + 1]
items['source.sha256'] = (run / 'source.sha256').read_bytes()
meta = {'node': args.node, 'snapshot_time_ns': time.time_ns(), 'live_incomplete': True,
        'files': {name: {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
                  for name, data in items.items()}}
items['snapshot.json'] = (json.dumps(meta, sort_keys=True, indent=2) + '\n').encode()
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as tar:
    for name, data in items.items():
        info = tarfile.TarInfo(name)
        info.size, info.mode = len(data), 0o600
        tar.addfile(info, io.BytesIO(data))
