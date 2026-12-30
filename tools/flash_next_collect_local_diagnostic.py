#!/usr/bin/env python3
"""Collect finished dual-node, node-local Flash-Next no-save diagnostic evidence.

This collector never signals processes or mutates source files. It creates a new
archive, takes stable pre-copy SHA256 manifests, streams regular files, verifies
every transferred byte, and validates the requested training evidence. It does
not assert model correctness, checkpoint recovery, throughput or MFU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

_HOSTS = ('job-7c3019b9-453e-4d8b-8cf6-21aa25efb70a-master-0',
          'job-7c3019b9-453e-4d8b-8cf6-21aa25efb70a-worker-0')
_KEY = '/share-mixed/project/eai_pwm/home/hcr/.ssh/id_ed25519_cuihu_internal'
_TRAIN_ROOT = re.compile(r'/tmp/flash-no-save-[0-9a-f]{24}/training')
_CONTROL_ROOT = re.compile(r'/tmp/flash-peer-activity\.[A-Za-z0-9]+')

# Runs on the source node. Uses only Python stdlib; validates stable file metadata
# before and after hashing/streaming and never follows a source symlink.
_REMOTE = r'''
import hashlib, json, os, stat, sys, tarfile
from pathlib import Path, PurePosixPath
mode, raw = sys.argv[1:3]
root = Path(raw)
if not root.is_absolute() or root.resolve(strict=True) != root or root.is_symlink() or not root.is_dir():
    raise RuntimeError('source root must be an existing canonical real directory')
def stable(path):
    st=os.lstat(path)
    if not stat.S_ISREG(st.st_mode): raise RuntimeError('non-regular source file: '+str(path))
    return st

def ident(st): return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]

def opened(path):
    fd=os.open(path, os.O_RDONLY | getattr(os,'O_NOFOLLOW',0))
    return os.fdopen(fd,'rb')

def valid_name(name):
    p=PurePosixPath(name)
    return bool(name) and not p.is_absolute() and all(x not in ('', '.', '..') for x in p.parts)
if mode=='manifest':
    # Exit files are checked by the controller. Refuse still-live train ranks.
    marker=str(root).encode()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid(): continue
        try: cmd=(proc/'cmdline').read_bytes().split(b'\0')
        except (OSError,ValueError): continue
        if marker in cmd and any(x==b'qwen_sft.train' for x in cmd):
            raise RuntimeError('training process is still alive: '+proc.name)
    entries=[]; forbidden=[]; total=0
    for base,dirs,files in os.walk(root,topdown=True,followlinks=False):
        dirs.sort();files.sort()
        for name in dirs:
            path=Path(base)/name
            if path.is_symlink(): raise RuntimeError('source directory symlink: '+str(path))
            if name.lower() in ('checkpoints','checkpoint'): forbidden.append(str(path.relative_to(root)))
        for name in files:
            path=Path(base)/name; rel=path.relative_to(root).as_posix()
            if not valid_name(rel): raise RuntimeError('unsafe relative path')
            if name.endswith('.distcp') or name in ('.metadata','latest_checkpointed_iteration.txt','completion.json','COMPLETE'):
                forbidden.append(rel)
            before=stable(path)
            if before.st_size > (128 << 20): raise RuntimeError('source file exceeds 128 MiB cap: '+rel)
            h=hashlib.sha256()
            with opened(path) as f:
                if ident(os.fstat(f.fileno()))!=ident(before): raise RuntimeError('source replaced before read: '+rel)
                for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
                after=os.fstat(f.fileno())
            if ident(before)!=ident(after) or ident(stable(path))!=ident(before):
                raise RuntimeError('source changed during manifest: '+rel)
            entries.append({'path':rel,'size':before.st_size,'sha256':h.hexdigest(),'stat':ident(before)})
            total+=before.st_size
            if len(entries)>20000 or total>(4<<30): raise RuntimeError('source exceeds collection cap')
    print(json.dumps({'entries':entries,'forbidden':forbidden,'total_bytes':total},separators=(',',':')))
elif mode=='tar':
    manifest=json.load(sys.stdin)
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as out:
        for entry in manifest['entries']:
            name=entry['path']
            if not valid_name(name): raise RuntimeError('unsafe manifest path')
            path=root.joinpath(*PurePosixPath(name).parts); before=stable(path)
            if ident(before)!=entry['stat']: raise RuntimeError('source changed after manifest: '+name)
            with opened(path) as f:
                if ident(os.fstat(f.fileno()))!=entry['stat']: raise RuntimeError('source replaced before transfer: '+name)
                info=tarfile.TarInfo(name);info.size=entry['size'];info.mode=0o600
                out.addfile(info,f)
                if ident(os.fstat(f.fileno()))!=entry['stat'] or ident(stable(path))!=entry['stat']:
                    raise RuntimeError('source changed during transfer: '+name)
else: raise ValueError('unknown mode')
'''


def _safe_rel(value):
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(x in ('', '.', '..') for x in path.parts):
        raise ValueError(f'unsafe archive path {value!r}')
    return path


class SSHSource:
    def __init__(self, host, key, root, *, local=False):
        self.host, self.key, self.root, self.local = host, str(key), str(root), local
        self.base = ([] if local else ['ssh', '-o', 'IdentityAgent=none', '-o', 'BatchMode=yes',
                    '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=8',
                    '-i', self.key, f'root@{host}'])

    def command(self, mode):
        args = ['/usr/bin/python3', '-c', _REMOTE, mode, self.root]
        return args if self.local else [*self.base, ' '.join(shlex.quote(x) for x in args)]

    def manifest(self):
        result = subprocess.run(self.command('manifest'), capture_output=True, check=True, timeout=300)
        return json.loads(result.stdout)

    def transfer(self, manifest, destination):
        expected = {}
        for entry in manifest['entries']:
            rel = str(_safe_rel(entry['path']))
            if rel in expected or type(entry['size']) is not int or entry['size'] < 0:
                raise ValueError('duplicate or invalid source manifest entry')
            if not re.fullmatch(r'[0-9a-f]{64}', entry['sha256']):
                raise ValueError('invalid source SHA256')
            expected[rel] = entry
        with tempfile.TemporaryFile() as stderr:
            proc = subprocess.Popen(self.command('tar'), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
            watchdog = threading.Timer(300, proc.kill)
            watchdog.start()
            try:
                proc.stdin.write(json.dumps(manifest, separators=(',', ':')).encode())
                proc.stdin.close()
                found = set()
                with tarfile.open(fileobj=proc.stdout, mode='r|*') as archive:
                    for member in archive:
                        name = str(_safe_rel(member.name))
                        if not member.isfile() or name not in expected or name in found or member.size != expected[name]['size']:
                            raise ValueError('archive differs from source manifest')
                        target = destination.joinpath(*PurePosixPath(name).parts)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        h = hashlib.sha256(); total = 0
                        with archive.extractfile(member) as source, target.open('xb') as out:
                            while chunk := source.read(1 << 20):
                                total += len(chunk); h.update(chunk); out.write(chunk)
                            out.flush(); os.fsync(out.fileno())
                        if total != member.size or h.hexdigest() != expected[name]['sha256']:
                            raise ValueError(f'copied file hash/length mismatch: {name}')
                        found.add(name)
                if found != set(expected):
                    raise ValueError('archive omitted manifest files')
                # Drain tar padding before closing, otherwise the remote writer
                # can receive SIGPIPE after a logically complete archive.
                while proc.stdout.read(1 << 20):
                    pass
                proc.stdout.close()
                status = proc.wait(timeout=300)
                if status:
                    stderr.seek(0)
                    raise RuntimeError(f'remote archive failed ({status}): {stderr.read(4096).decode(errors="replace")}')
            except BaseException:
                proc.kill(); proc.wait()
                raise
            finally:
                watchdog.cancel()
        return {'files': len(expected), 'bytes': sum(e['size'] for e in expected.values())}


def _json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'nonfinite {x}')))


def _jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'nonfinite {x}')))
                for line in stream if line.strip()]


def validate_training(node_roots, *, steps, ga, exit_codes):
    """Validate copied evidence. No claim of trained model quality or MFU."""
    if type(steps) is not int or steps < 1 or type(ga) is not int or ga < 1 or len(node_roots) != 2:
        raise ValueError('invalid diagnostic geometry')
    issues, step_changes, proof_hashes = [], {i: 0 for i in range(1, steps + 1)}, set()
    if exit_codes != [0, 0]:
        issues.append(f'launcher exit codes: {exit_codes}')
    for node, root in enumerate(map(Path, node_roots)):
        if not (root / 'DIAGNOSTIC_NOT_RESUMABLE').is_file():
            issues.append(f'node{node} missing non-resumable marker')
        for p in root.rglob('*'):
            if (p.name.lower() in ('checkpoint', 'checkpoints') or p.name.endswith('.distcp')
                    or p.name in ('.metadata', 'latest_checkpointed_iteration.txt', 'completion.json', 'COMPLETE')):
                issues.append(f'node{node} forbidden checkpoint artifact {p.relative_to(root)}')
            relative = p.relative_to(root).as_posix()
            owner = re.fullmatch(r'(?:trace|router_metrics)/dp_rank_(\d{5})\.jsonl', relative)
            owner = owner or re.fullmatch(r'(?:parameters|frozen_engram)_dp_rank_(\d{5})\.json', relative)
            owner = owner or re.fullmatch(r'cpu_optimizer_events/rank_(\d{5})\.jsonl', relative)
            owner = owner or re.fullmatch(r'cpu_optimizer_audit/iter_\d+/rank_(\d{5})_\d+\.json', relative)
            if owner and not node * 8 <= int(owner.group(1)) < (node + 1) * 8:
                issues.append(f'node{node} contains another node\'s rank file {relative}')
        for rank in range(node * 8, (node + 1) * 8):
            try:
                params = _json(root / f'parameters_dp_rank_{rank:05d}.json')
                frozen = _json(root / f'frozen_engram_dp_rank_{rank:05d}.json')
                start = params['frozen_engram']
                replay = params['fresh_import_replay']
                if (not re.fullmatch(r'[0-9a-f]{64}', replay['proof_sha256'])
                        or (replay['source_keys'], replay['mtp_keys'], replay['ple_keys']) != (1658, 31, 128)):
                    raise ValueError('fresh replay evidence missing')
                proof_hashes.add(replay['proof_sha256'])
                if (frozen['device'] != 'cpu' or frozen['dtype'] != 'torch.bfloat16'
                        or frozen['shape'] != [20_000_096, 160]
                        or frozen['global_rows'] != [rank * 20_000_096, (rank + 1) * 20_000_096]
                        or frozen['start_sha256'] != frozen['end_sha256']
                        or frozen['start_sha256'] != start['start_sha256']
                        or not re.fullmatch(r'[0-9a-f]{64}', frozen['start_sha256'])
                        or frozen['optimizer_alias_found'] is not False or frozen['host_optimizer_found'] is not False
                        or frozen['lookup_group']['mode'] != 'dedicated'
                        or frozen['lookup_group']['world_ranks'] != list(range(16))):
                    raise ValueError('frozen Engram report mismatch')
                trace = _jsonl(root / 'trace' / f'dp_rank_{rank:05d}.jsonl')
                if len(trace) != steps * ga:
                    raise ValueError(f'trace rows {len(trace)} != {steps * ga}')
                for i, row in enumerate(trace):
                    iteration = i // ga + 1
                    if (row['rank'] != rank or row['iteration'] != iteration or row['optimizer_step'] != iteration
                            or row['global_id'] != i or not math.isfinite(row['loss'])
                            or row['grad_norm'] is None or not math.isfinite(row['grad_norm'])
                            or len(row['qsa_loss_sums']) != 13 or len(row['qsa_loss_queries']) != 13
                            or any(not math.isfinite(x) for x in row['qsa_loss_sums'])
                            or any(type(x) is not int or x < 0 for x in row['qsa_loss_queries'])):
                        raise ValueError(f'invalid trace at slot {i}')
                routers = _jsonl(root / 'router_metrics' / f'dp_rank_{rank:05d}.jsonl')
                if len(routers) != steps:
                    raise ValueError(f'router rows {len(routers)} != {steps}')
                for i, row in enumerate(routers, 1):
                    if (row['rank'] != rank or row['iteration'] != i or row['microbatches'] != ga
                            or row['first_global_slot'] != (i - 1) * ga or len(row['layers']) != 49
                            or {x['layer'] for x in row['layers']} != {*(f'trunk.{j}' for j in range(48)), 'mtp.0'}):
                        raise ValueError(f'invalid router identity at iteration {i}')
                    for layer in row['layers']:
                        if (layer['omitted_assignments'] != 0 or layer['actual_assignments'] != layer['expected_assignments']
                                or sum(layer['expert_counts']) != layer['actual_assignments']
                                or layer['useful_assignments'] != layer['useful_tokens'] * layer['topk']):
                            raise ValueError(f'invalid router assignments at iteration {i}')
                for iteration in range(1, steps + 1):
                    directory = root / 'cpu_optimizer_audit' / f'iter_{iteration:07d}'
                    paths = list(directory.glob(f'rank_{rank:05d}_*.json'))
                    if len(paths) != 1:
                        raise ValueError(f'optimizer sample files {len(paths)} at iteration {iteration}')
                    audit = _json(paths[0]); samples = audit['samples']
                    if (audit['rank'] != rank or audit['iteration'] != iteration
                            or audit['optimizer_class'] != 'BucketedCPUShardAdamW'
                            or audit['optimizer_instances'] != 1 or not samples
                            or not any(type(s.get('step')) is int and s['step'] > 0 for s in samples)):
                        raise ValueError(f'invalid optimizer audit at iteration {iteration}')
                    for sample in samples:
                        if (sample['master_device'] != 'cpu' or sample['master_dtype'] != 'torch.float32'
                                or sample['moments_device'] != 'cpu' or sample['moments_dtype'] != 'torch.float32'
                                or type(sample['step']) is not int or not 0 <= sample['step'] <= iteration
                                or type(sample['sampled_values']) is not int or sample['sampled_values'] < 1
                                or type(sample['master_changed_values']) is not int
                                or not 0 <= sample['master_changed_values'] <= sample['sampled_values']):
                            raise ValueError(f'invalid optimizer sample at iteration {iteration}')
                        step_changes[iteration] += sample['master_changed_values']
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issues.append(f'node{node} rank{rank}: {type(exc).__name__}: {exc}')
    if any(value <= 0 for value in step_changes.values()):
        issues.append('one or more steps have no sampled CPU master changes across all ranks')
    if len(proof_hashes) != 1:
        issues.append('fresh import proof hash differs or is missing across ranks')
    return {'status': 'DIAGNOSTIC_COMPLETE' if not issues else 'INCOMPLETE', 'issues': issues,
            'expected_steps': steps, 'gradient_accumulation': ga, 'world_size': 16,
            'sampled_master_changed_by_step': step_changes,
            'limitations': ['diagnostic only; no checkpoint or recovery validation',
                            'optimizer and model changes are samples, not exhaustive coverage',
                            'no FLOP calibration or MFU measured']}


def collect(run_dir, archive, *, steps, ga, hosts=_HOSTS, key=_KEY, local=False):
    run_dir, archive = Path(run_dir), Path(archive)
    # A completion marker is a necessary precondition, not proof of successful training.
    node_dirs = [run_dir / f'diagnostic-node{i}' for i in range(2)]
    exits = []
    for node in node_dirs:
        exit_path = node / 'exit'
        if not exit_path.is_file():
            raise RuntimeError('both launcher exit markers are required before collection')
        text = exit_path.read_text().strip()
        if not re.fullmatch(r'[0-9]+', text):
            raise ValueError('invalid launcher exit marker')
        exits.append(int(text))
    sources = []
    for node in node_dirs:
        parent = node.joinpath('local-training-path').read_text().strip()
        control = node.joinpath('local-control-path').read_text().strip()
        training = str(PurePosixPath(parent) / 'training')
        if not local and (not _TRAIN_ROOT.fullmatch(training) or not _CONTROL_ROOT.fullmatch(control)):
            raise ValueError('unexpected node-local diagnostic path')
        sources.append((training, control))
    archive.mkdir(parents=False, exist_ok=False)
    (archive / 'INCOMPLETE').write_text('Collection started; only validation.json may report completion.\n')
    info = {'run_dir': str(run_dir.resolve()), 'steps': steps, 'ga': ga, 'exit_codes': exits,
            'sources': sources, 'started_ns': time.time_ns()}
    (archive / 'collection.json').write_text(json.dumps(info, indent=2) + '\n')
    errors = []
    def one(node):
        records, node_errors = {}, []
        for kind, source in zip(('training', 'control'), sources[node], strict=True):
            try:
                target = archive / f'node{node}' / kind
                target.mkdir(parents=True, exist_ok=True)
                transport = SSHSource(hosts[node], key, source, local=local)
                manifest = transport.manifest()
                (archive / f'node{node}-{kind}-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
                records[kind] = transport.transfer(manifest, target)
                records[kind]['forbidden'] = manifest['forbidden']
                if kind == 'training' and manifest['forbidden']:
                    node_errors.append(f'node{node} forbidden checkpoint artifact(s): {manifest["forbidden"]}')
            except Exception as exc:
                node_errors.append(f'node{node} {kind}: {type(exc).__name__}: {exc}')
        records['errors'] = node_errors
        return records
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(one, n) for n in range(2)]
        for node, future in enumerate(futures):
            try:
                info[f'node{node}'] = future.result()
                errors.extend(info[f'node{node}']['errors'])
            except Exception as exc:
                errors.append(f'node{node}: {type(exc).__name__}: {exc}')
    result = validate_training([archive/'node0'/'training', archive/'node1'/'training'],
                               steps=steps, ga=ga, exit_codes=exits)
    result['issues'].extend(errors)
    if errors:
        result['status'] = 'INCOMPLETE'
    result['collection'] = info
    output, temporary = archive/'validation.json', archive/'validation.json.tmp'
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, output)
    directory_fd = os.open(archive, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    if result['status'] == 'DIAGNOSTIC_COMPLETE':
        (archive/'INCOMPLETE').unlink()
        directory_fd = os.open(archive, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--ga', type=int, default=1)
    parser.add_argument('--ssh-key', default=_KEY)
    args = parser.parse_args()
    result = collect(args.run_dir, args.archive, steps=args.steps, ga=args.ga, key=args.ssh_key)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['status'] == 'DIAGNOSTIC_COMPLETE' else 1


if __name__ == '__main__':
    sys.exit(main())
