"""Lock and reap one synthetic grouped-RMSNorm ptxas diagnostic on one GPU."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from owner_mfsdp_tiny_node_guard import (check_identity, drain_owned_children, ensure_running_gpu_exclusive,
    host_preflight, make_worker_env, private_file, source_preflight, validate_runtime_origins,
    validate_driver_compile)
from owner_placement_nccl_runner import ensure_gpu_idle, lock_devices
from owner_subreaper_guard import _run_subreaped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-single-op', action='store_true')
    parser.add_argument('--identity-file', type=Path, required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--megatron-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.enable_single_op or not 0 <= args.device <= 7:
        parser.error('explicit single-op opt-in and one physical GPU index required')
    identity = check_identity(json.loads(private_file(args.identity_file).read_text()))
    if not args.out.is_absolute() or not args.out.parent.resolve(strict=True).is_relative_to(Path('/tmp')):
        raise ValueError('output must be node-local /tmp')
    args.out.mkdir(mode=0o700)
    fds = lock_devices([args.device])
    result = None
    try:
        hashes = source_preflight(identity, args.root, args.config, args.python, args.megatron_root, None)
        env = make_worker_env(os.environ, identity=identity, node=0, devices=[args.device],
                              root=args.root, config=args.config, megatron_root=args.megatron_root)
        cache, pycache = args.out / 'triton-cache', args.out / 'pycache'
        cache.mkdir(mode=0o700); pycache.mkdir(mode=0o700)
        env.update({'OWNER_SINGLE_OP_ENABLE': '1', 'TRITON_CACHE_DIR': str(cache.resolve()),
                    'PYTHONPYCACHEPREFIX': str(pycache.resolve())})
        runtime = validate_runtime_origins(args.python, None, env)
        if runtime['runtime_sha256'] != identity['runtime_sha256']:
            raise ValueError('runtime SHA mismatch')
        driver_compile = validate_driver_compile(identity, runtime, args.python, env)
        for _ in range(2):
            host_preflight(); ensure_gpu_idle([args.device]); time.sleep(.2)
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                             '--format=csv,noheader,nounits'], text=True, timeout=10)
        pairs = [line.strip().split(', ') for line in inventory.splitlines()]
        if [str(args.device), args.gpu_uuid] not in pairs:
            raise ValueError('GPU UUID differs from preregistered device')
        last = [0.0]
        def health():
            if time.monotonic() - last[0] > 2:
                host_preflight(); ensure_running_gpu_exclusive([args.device]); last[0] = time.monotonic()
        command = [str(args.python.absolute()), str(args.root.resolve() / 'tests/contract/owner_mfsdp_tiny_ptxas_op.py')]
        code, cleanup = _run_subreaped(command, env, args.out / 'launcher.log', 300,
                                       grace_seconds=5, drain_seconds=20, healthcheck=health)
        if not cleanup['tree_empty_echild']:
            drain_owned_children()
        ok = (code == 0 and cleanup['tree_empty_echild'] and not cleanup['timed_out']
              and not cleanup['interrupted'] and not cleanup['health_abort'])
        if cleanup['tree_empty_echild']:
            ensure_gpu_idle([args.device])
        log = (args.out / 'launcher.log').read_text()
        report = None
        if ok:
            rows = [json.loads(line) for line in log.splitlines() if line.startswith('{')]
            report = rows[-1] if rows else None
            ok = (isinstance(report, dict) and report.get('status') == 'PASS'
                  and report.get('dtype') == 'BF16' and len(list(cache.rglob('*.cubin'))) >= 3)
        result = {'status': 'PASS' if ok else 'FAIL', 'device': args.device, 'gpu_uuid': args.gpu_uuid,
                  'exit_code': code, 'cleanup': cleanup, 'source_hashes': hashes, 'runtime': runtime,
                  'driver_compile': driver_compile,
                  'kernel_report': report, 'scope': 'one synthetic operator; no model weights or MFU'}
        return 0 if ok else 1
    finally:
        error = sys.exc_info()[1]
        watched = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
        old = {sig: signal.signal(sig, lambda *_: None) for sig in watched}
        try:
            while True:
                try:
                    drain_owned_children(); break
                except BaseException:
                    time.sleep(.25)
        finally:
            for fd in fds: os.close(fd)
            for sig, previous in old.items(): signal.signal(sig, previous)
        if result is None:
            result = {'status': 'FAIL', 'device': args.device, 'gpu_uuid': args.gpu_uuid,
                      'exception': f'{type(error).__name__}: {error}' if error else 'unknown'}
        (args.out / 'guard-result.json').write_text(json.dumps(result, sort_keys=True) + '\n')
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
