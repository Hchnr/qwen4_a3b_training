"""Single-node synthetic probe: cooperating locks held until descendants exit."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time

PREFIXES = ('qwen-selective-gpu', 'qwen-expert-retain-gpu', 'qwen-flash-next-gpu',
            'qwen-offset-gpu', 'qwen-overlap-world4-gpu', 'qwen-qsa-gpu')
parser = argparse.ArgumentParser()
parser.add_argument('--mode', required=True, choices=('probe', 'run', 'cpu-contract', 'mock'))
parser.add_argument('--root', required=True)
parser.add_argument('--lock-root', default='/tmp')
parser.add_argument('--mock-script')
args = parser.parse_args()
if args.mode in ('probe', 'run') and args.lock_root != '/tmp':
    raise SystemExit('real admission must use the canonical lock root')
paths = [f'{args.lock_root}/{p}{i}.lock' for p in PREFIXES for i in range(8)]
paths += [f'{args.lock_root}/{p}{i}.lock' for p in ('qwen-flash-next-gpu', 'qwen-qsa-gpu')
          for i in ('01', '23', '45', '67')]
paths += [f'{args.lock_root}/flash-b759-pin-micro.gpu7.lock']
held = []
for path in sorted(paths):
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        os.close(fd)
        print(f'LOCK_BUSY {path}', flush=True)
        sys.exit(2)
    held.append(fd)
for path, fd in zip(sorted(paths), held, strict=True):
    named, actual = os.stat(path, follow_symlinks=False), os.fstat(fd)
    if (not stat.S_ISREG(named.st_mode) or not stat.S_ISREG(actual.st_mode)
            or (named.st_dev, named.st_ino) != (actual.st_dev, actual.st_ino)):
        raise RuntimeError(f'lock identity changed: {path}')
print(f'LOCKS_ACQUIRED {len(held)}', flush=True)
if args.mode == 'probe':
    sys.exit(0)
if args.mode == 'mock' and not args.mock_script:
    raise SystemExit('mock mode requires a script')

expected = ['GPU-e00e2a25-d61a-b035-702d-150ccbc0d048', 'GPU-dc045579-4109-fbe0-97e2-3b694ee73e6c',
            'GPU-cc383860-54d3-cd30-ab7a-b01d84882b9d', 'GPU-f749b8ec-8b52-819c-52d1-2aac9a46c253']

def check_gpu():
    def q(args):
        return subprocess.check_output(['nvidia-smi', args, '--format=csv,noheader,nounits'],
                                       text=True, timeout=8).strip().splitlines()
    gpus, apps = q('--query-gpu=index,uuid,memory.used,utilization.gpu'), q('--query-compute-apps=pid')
    if len(gpus) != 8 or apps:
        raise RuntimeError('GPU count or compute apps unexpected')
    for i, line in enumerate(gpus):
        index, uuid, mem, util = [x.strip() for x in line.split(',')]
        if int(index) != i or int(mem) > 3 or int(util) != 0 or (i < 4 and uuid != expected[i]):
            raise RuntimeError(f'GPU pre/post-check failed at {i}')
    return gpus

# Ensure our orphaned children are reparented to this guard and checked before
# locks can be released. SIGTERM causes our owned process group to be stopped.
if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER failed')

def interrupted(signum, _frame):
    raise KeyboardInterrupt(f'guard signal {signum}')
for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(sig, interrupted)

if args.mode == 'run':
    print('GPU_PRECHECK', json.dumps(check_gpu()), flush=True)
root = Path(args.root)
env = os.environ.copy()
for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK', 'ROLE_RANK',
            'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT', 'TORCHELASTIC_RUN_ID',
            'TORCHELASTIC_RESTART_COUNT', 'TORCHELASTIC_MAX_RESTARTS', 'TORCHELASTIC_ERROR_FILE'):
    env.pop(key, None)
old_pythonpath = env.get('PYTHONPATH', '')
env['PYTHONPATH'] = str(root / 'src') + (os.pathsep + old_pythonpath if old_pythonpath else '')
if args.mode == 'run':
    env.update(OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='0,1,2,3')
elif args.mode == 'cpu-contract':
    env.update(OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
log = root / 'run' / ('mock.log' if args.mode == 'mock' else f'{args.mode}.log')
if args.mode != 'mock':
    backend = 'nccl' if args.mode == 'run' else 'gloo'
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               '--node-rank=0', '--nproc-per-node=4',
               str(root / 'run' / 'flash_next_frozen_lookup_device_contract.py'), '--backend', backend]
else:
    command = [sys.executable, args.mock_script]
proc = None
code = None
reason = 'not_started'
try:
    with log.open('x') as out:
        proc = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            code = proc.wait(timeout=100)
            reason = 'complete'
            print('WORKLOAD_EXIT', code, flush=True)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as e:
            reason = f'interrupted:{type(e).__name__}'
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                code = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                code = proc.wait()
finally:
    # Never release the lock on a live adopted child; on abnormal escape we
    # report and wait rather than killing a process with an unverified identity.
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            print('WAITING_FOR_CHILDREN', flush=True)
            time.sleep(0.5)
    print('ECHILD', flush=True)
    if args.mode == 'run':
        print('GPU_POSTCHECK', json.dumps(check_gpu()), flush=True)
    print('LAUNCH_RESULT', json.dumps({'returncode': code, 'reason': reason}), flush=True)
if code != 0 or reason != 'complete':
    raise SystemExit(1)
if args.mode == 'mock':
    print('MOCK_COMPLETE', flush=True)
    sys.exit(0)
lines = log.read_text()
if any(f'rank {rank}: {backend} frozen host lookup A/A and A/B PASS' not in lines for rank in range(4)):
    raise SystemExit('missing rank success record')
print('PRE_REGISTERED_CONTRACT_PASS', flush=True)
