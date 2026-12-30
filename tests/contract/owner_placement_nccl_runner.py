"""Guarded local WORLD4 synthetic EP placement contract; never a performance test."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from owner_subreaper_guard import _run_subreaped


def parse_devices(raw):
    devices = raw.split(',')
    if len(devices) != 4 or any(not x.isdecimal() for x in devices):
        raise ValueError('exactly four numeric GPU indices required')
    result = [int(x) for x in devices]
    if len(set(result)) != 4 or any(x > 7 for x in result):
        raise ValueError('distinct physical GPU indices in [0, 7] required')
    return result


def lock_devices(devices, lock_root=Path('/tmp')):
    """Atomically acquire applicable project per-device and pair namespaces."""
    held = []
    try:
        groups = ('selective', 'expert-retain', 'flash-next', 'offset', 'overlap-world4', 'qsa')
        names = {f'qwen-{group}-gpu{device}.lock' for device in devices for group in groups}
        for first in (0, 2, 4, 6):
            if first in devices or first + 1 in devices:
                for group in ('flash-next', 'qsa'):
                    names.add(f'qwen-{group}-gpu{first}{first + 1}.lock')
        for name in sorted(names):
            path = lock_root / name
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except Exception:
                os.close(fd)
                raise
            held.append(fd)
        return held
    except Exception:
        for fd in held:
            os.close(fd)
        raise


def ensure_gpu_idle(devices):
    query = lambda fields: subprocess.check_output(
        ['nvidia-smi', *fields, '--format=csv,noheader,nounits'], text=True, timeout=10)
    mapping = {}
    for line in query(['--query-gpu=index,uuid,memory.used']).splitlines():
        index, uuid, memory = [x.strip() for x in line.split(',')]
        mapping[int(index)] = (uuid, int(memory))
    if any(d not in mapping or mapping[d][1] > 16 for d in devices):
        raise RuntimeError('target GPU missing or memory not idle')
    active = {line.split(',')[0].strip() for line in
              query(['--query-compute-apps=gpu_uuid,used_gpu_memory']).splitlines() if line.strip()}
    if any(mapping[d][0] in active for d in devices):
        raise RuntimeError('target GPU has active compute app')


def worker_environment(root, backend, devices, source):
    # Do not inherit an unknown timeout/dump/blocking policy or a different
    # communication topology from the caller's training shell.
    rejected = ('RANK', 'WORLD', 'LOCAL', 'GROUP', 'MASTER', 'TORCHELASTIC_', 'OWNER_TEST_',
                'CUDA_VISIBLE_DEVICES', 'CUDA_LAUNCH_BLOCKING', 'NCCL_', 'TORCH_NCCL_')
    env = {key: value for key, value in source.items() if not key.startswith(rejected)}
    env.update({'CUDA_VISIBLE_DEVICES': ','.join(map(str, devices)), 'OMP_NUM_THREADS': '1',
                'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OWNER_TEST_BACKEND': backend,
                'PYTHONPATH': str(root / 'src') + ':' + str(root), 'PYTHONDONTWRITEBYTECODE': '1',
                'NCCL_DEBUG': 'WARN', 'TORCH_NCCL_BLOCKING_WAIT': '0',
                'TORCH_NCCL_DUMP_ON_TIMEOUT': '0', 'TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC': '2000'})
    if devices:
        env['OWNER_TEST_ENABLE_NCCL'] = '1'
    return env


def wait_for_echild():
    """If drain times out, retain acquired locks until the kernel reports ECHILD."""
    watched = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    old = {sig: signal.signal(sig, lambda *_: None) for sig in watched}
    try:
        while True:
            try:
                pid, _status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                time.sleep(.1)
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('gloo', 'nccl'), required=True)
    parser.add_argument('--devices', default='', help='four physical GPU indices; NCCL only')
    args = parser.parse_args()
    if args.backend == 'gloo' and args.devices:
        parser.error('Gloo CPU mode must not name devices')
    try:
        devices = parse_devices(args.devices) if args.backend == 'nccl' else []
    except ValueError as exc:
        parser.error(str(exc))
    root = Path(__file__).resolve().parents[2]
    held = lock_devices(devices) if devices else []
    try:
        if devices:
            ensure_gpu_idle(devices)
        output = Path(tempfile.mkdtemp(prefix=f'flash-owner-{args.backend}-', dir='/tmp'))
        env = worker_environment(root, args.backend, devices, os.environ)
        results = {}
        for mode in ('normal', 'fault'):
            folder = output / mode
            folder.mkdir(mode=0o700)
            mode_env = {**env, 'OWNER_TEST_MODE': mode, 'OWNER_TEST_OUTPUT': str(folder)}
            cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4',
                   '--nnodes=1', '--max-restarts=0', str(root / 'tests/contract/owner_placement_nccl_worker.py')]
            code, cleanup = _run_subreaped(cmd, mode_env, folder / 'launcher.log', 180,
                                          grace_seconds=5, drain_seconds=20)
            if not cleanup['tree_empty_echild']:
                print(json.dumps({'mode': mode, 'error': 'unreaped_children_locks_retained'}), flush=True)
                wait_for_echild()
                # A late ECHILD cannot change the already failed contract result.
                results[mode] = {'pass': False, 'exit_code': code, 'cleanup': cleanup}
                break
            log = (folder / 'launcher.log').read_text()
            if mode == 'normal':
                rows = []
                for rank in range(4):
                    try:
                        rows.append(json.loads((folder / f'rank{rank}.json').read_text()))
                    except (OSError, ValueError):
                        rows.append(None)
                expected = [{'rank': rank, 'status': 'PASS', 'scenarios': 3, 'arms': 3,
                             'updates_per_arm': 2, 'rtol': 0.02 if devices else 1e-10,
                             'atol': 0.003 if devices else 1e-10,
                             'max_relative_l2': 0.01 if devices else 1e-10,
                             'backend': args.backend,
                             'expert_dtype': 'torch.bfloat16' if devices else 'torch.float64',
                             'master_dtype': 'torch.float32' if devices else 'torch.float64'}
                            for rank in range(4)]
                correct = code == 0
                for row, fixed in zip(rows, expected, strict=True):
                    if not isinstance(row, dict):
                        correct = False
                        continue
                    observed = row.get('observed_differences')
                    core = {key: value for key, value in row.items() if key != 'observed_differences'}
                    if (core != fixed or not isinstance(observed, dict)
                            or set(observed) != {'comparisons', 'max_absolute', 'max_relative_l2'}
                            or type(observed['comparisons']) is not int or observed['comparisons'] <= 0
                            or not math.isfinite(observed['max_absolute']) or observed['max_absolute'] < 0
                            or not math.isfinite(observed['max_relative_l2'])
                            or not 0 <= observed['max_relative_l2'] <= fixed['max_relative_l2']):
                        correct = False
            else:
                correct = code != 0 and 'INJECTED_RANK_2_FAILURE' in log
            valid = (correct and not cleanup['timed_out'] and not cleanup['interrupted']
                     and not cleanup['health_abort'])
            results[mode] = {'pass': valid, 'exit_code': code, 'cleanup': cleanup}
            print(json.dumps({'mode': mode, **results[mode]}, sort_keys=True), flush=True)
        final = {'status': 'PASS' if len(results) == 2 and all(r['pass'] for r in results.values()) else 'FAIL',
                 'scope': f'synthetic WORLD4 {args.backend}, not Megatron/MFSDP/TE/checkpoint/MFU',
                 'results': results}
        (output / 'summary.json').write_text(json.dumps(final, sort_keys=True) + '\n')
        print(json.dumps({'result': final['status'], 'output': str(output)}, sort_keys=True), flush=True)
        return 0 if final['status'] == 'PASS' else 1
    finally:
        for fd in held:
            os.close(fd)


if __name__ == '__main__':
    raise SystemExit(main())
