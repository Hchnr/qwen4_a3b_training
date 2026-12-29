#!/usr/bin/env python3
"""Poll fresh node-local evidence and calculate a conditional step 2--5 MFU.

Requires an already running, separately admitted job. Never launches or
signals training. Individual snapshots need not be simultaneous. Existing MFU
estimator validates all 16 ranks, step identities, actual router no-drop,
tokens, worker log skip/NaN, and input model geometry before returning output.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument('--run', type=Path, required=True, help='identical absolute node-local snapshot directory')
parser.add_argument('--snapshot-script', type=Path, required=True,
                    help='identical absolute node-local snapshot helper (outside the training snapshot)')
parser.add_argument('--host', action='append', required=True, help='ordered SSH hosts, master then worker')
parser.add_argument('--model-config', required=True)
parser.add_argument('--weight-shapes', required=True)
parser.add_argument('--estimator', type=Path, required=True)
parser.add_argument('--estimator-src', required=True)
parser.add_argument('--expected-manifest-sha256', required=True)
parser.add_argument('--output', type=Path, required=True, help='new directory; never overwrite previous results')
parser.add_argument('--timeout', type=int, default=1200)
args = parser.parse_args()
if len(args.host) != 2 or args.timeout < 1 or not args.run.is_absolute() or not args.snapshot_script.is_absolute():
    parser.error('require two ordered hosts, absolute run/helper paths and positive timeout')
args.output.mkdir(mode=0o700)  # Exclusive; preserves every previous attempt.
end = time.monotonic() + args.timeout
errors = []
while time.monotonic() < end:
    try:
        with tempfile.TemporaryDirectory(prefix='candidate-', dir=args.output) as tmp:
            tmp = Path(tmp)
            for node, host in enumerate(args.host):
                # Paths used in the remote shell are strictly constrained.
                run = str(args.run)
                helper = str(args.snapshot_script)
                if any(c not in '/_-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.'
                       for c in run + helper):
                    raise ValueError('unsafe run or snapshot helper path')
                remote = (f'/usr/bin/python3 {helper} '
                          f'--run {run} --node {node}')
                result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', host, remote],
                                        capture_output=True, timeout=40, check=True)
                dest = tmp / f'node{node}'
                dest.mkdir()
                with tarfile.open(fileobj=io.BytesIO(result.stdout), mode='r:') as tar:
                    for member in tar:
                        p = Path(member.name)
                        if p.is_absolute() or '..' in p.parts or not member.isfile():
                            raise ValueError('unsafe snapshot entry')
                        data = tar.extractfile(member).read()
                        target = dest / p
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                meta = json.loads((dest / 'snapshot.json').read_text())
                if meta['node'] != node:
                    raise ValueError('snapshot node identity differs')
                for name, entry in meta['files'].items():
                    data = (dest / name).read_bytes()
                    if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
                        raise ValueError('snapshot SHA mismatch')
            if (tmp / 'node0/source.sha256').read_bytes() != (tmp / 'node1/source.sha256').read_bytes():
                raise ValueError('node source manifests differ')
            manifest = (tmp / 'node0/source.sha256').read_bytes()
            if hashlib.sha256(manifest).hexdigest() != args.expected_manifest_sha256:
                raise ValueError('node manifest is not the pinned candidate')
            cmd = [sys.executable, str(args.estimator), '--node-training', str(tmp / 'node0/training'),
                   '--node-training', str(tmp / 'node1/training'), '--model-config', args.model_config,
                   '--weight-shapes', args.weight_shapes, '--log', str(tmp / 'node1/train.log'),
                   '--first', '2', '--last', '5', '--ga', '4', '--seqlen', '2048', '--engram-mode', 'frozen']
            env = dict(os.environ, PYTHONPATH=args.estimator_src)
            report = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=True)
            parsed = json.loads(report.stdout)
            if parsed.get('window') != [2, 5] or parsed.get('kind') != 'ASSUMPTION_BASED_ESTIMATE_NOT_AUDITED':
                raise ValueError('unexpected estimator result or interval')
            # The estimator authenticates every input. Keep those paths valid
            # after publishing the successful snapshot out of the temp dir.
            parsed['input_sha256'] = {
                key.replace(str(tmp) + '/', str(args.output) + '/', 1): value
                for key, value in parsed['input_sha256'].items()
            }
            (tmp / 'estimate-step2-5.json').write_text(json.dumps(parsed, indent=2, sort_keys=True) + '\n')
            # Move each validated snapshot atomically within the exclusive output.
            for child in tmp.iterdir():
                child.rename(args.output / child.name)
            print(json.dumps({'status': 'PASS_CONDITIONAL_ESTIMATE', 'output': str(args.output),
                              'mfu_percent': parsed['estimated_mfu_percent'],
                              'useful_tokens_per_second': parsed['useful_tokens_per_second'],
                              'warning': parsed['result_warning']}))
            break
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, tarfile.TarError) as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
        time.sleep(min(15, max(0, end - time.monotonic())))
else:
    (args.output / 'incomplete.json').write_text(json.dumps({'status': 'INCOMPLETE', 'errors': errors[-10:]}, indent=2))
    raise SystemExit('timed out waiting for complete step 2--5 evidence; no MFU reported')
