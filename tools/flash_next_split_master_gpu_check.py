"""Cooperative master GPU6 guard for the synthetic split-master contract."""
import fcntl
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time

if not os.environ.get('HOSTNAME', '').endswith('master-0'):
    raise SystemExit('must run on the assigned master node')
if os.environ.get('CUDA_VISIBLE_DEVICES') != '6':
    raise SystemExit('must select only physical GPU6')

LOCKS = ('qwen-expert-retain-gpu6.lock', 'qwen-flash-next-gpu6.lock',
         'qwen-flash-next-gpu67.lock', 'qwen-offset-gpu6.lock',
         'qwen-overlap-world4-gpu6.lock', 'qwen-qsa-gpu6.lock',
         'qwen-selective-gpu6.lock')


def query(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True, timeout=8).strip().splitlines()


def sample():
    root = Path('/sys/fs/cgroup')
    current = int((root / 'memory.current').read_text())
    maximum = int((root / 'memory.max').read_text())
    pressure = next(x for x in (root / 'memory.pressure').read_text().splitlines() if x.startswith('full '))
    psi = float(next(x.split('=', 1)[1] for x in pressure.split() if x.startswith('avg10=')))
    if maximum - current < 192 * 1024**3 or psi > 1:
        raise RuntimeError('memory guard rejected')
    cards = query('--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits')
    rows = [list(map(str.strip, line.split(','))) for line in cards if line.split(',')[0].strip() == '6']
    if len(rows) != 1:
        raise RuntimeError('GPU6 inventory missing')
    _, uuid, memory, util = rows[0]
    apps = query('--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits')
    apps = [x for x in apps if x.split(',')[0].strip() == uuid]
    return uuid, int(memory), int(util), apps, round((maximum-current) / 1024**3, 2), psi


def main():
    handles = []
    child = None
    workspace = None
    try:
        os.chdir(Path(__file__).resolve().parents[1])
        for name in LOCKS:
            handle = open(Path('/tmp') / name, 'a')
            handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = [sample() for _ in range(3)]
        if any(m > 3 or u or apps for _, m, u, apps, _, _ in initial):
            raise RuntimeError('GPU6 admission rejected')
        if len({x[0] for x in initial}) != 1:
            raise RuntimeError('GPU6 UUID changed')
        env = dict(os.environ, PYTHONPATH='src:.', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        workspace = tempfile.mkdtemp(prefix='flash-split-synthetic-')
        max_apps, minimum_headroom, max_psi = 0, float('inf'), 0.0
        phases = [
            [sys.executable, '-m', 'pytest', '-q',
             'tests/unit/test_flash_next_split_adamw_reference.py::test_cuda_bf16_shards_match_real_bucketed_adamw'],
            [sys.executable, 'tools/flash_next_split_gpu_restart_probe.py', 'save', workspace],
            [sys.executable, 'tools/flash_next_split_gpu_restart_probe.py', 'resume', workspace],
        ]
        for phase in phases:
            child = subprocess.Popen(phase, env=env, start_new_session=True)
            deadline = time.monotonic() + 120
            while child.poll() is None:
                uuid, mem, util, apps, headroom, psi = sample()
                if uuid != initial[0][0] or len(apps) > 1:
                    raise RuntimeError('GPU identity or application count guard')
                if apps and child.poll() is None:
                    links = []
                    for entry in Path(f'/proc/{child.pid}/fd').iterdir():
                        try:
                            links.append(os.readlink(entry))
                        except FileNotFoundError:
                            pass
                    if '/dev/nvidia6' not in links:
                        raise RuntimeError('GPU app not tied to test device handle')
                max_apps = max(max_apps, len(apps))
                minimum_headroom = min(minimum_headroom, headroom)
                max_psi = max(max_psi, psi)
                if time.monotonic() >= deadline:
                    raise RuntimeError('test timeout')
                time.sleep(0.5)
            rc = child.wait()
            if rc:
                raise RuntimeError(f'GPU contract exit {rc}')
            # NVML may lag process exit: drain before starting the next process.
            for _ in range(30):
                uuid, mem, util, apps, _, _ = sample()
                if uuid == initial[0][0] and mem <= 3 and util == 0 and not apps:
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError('GPU did not drain')
        print(f'PASS three_child_exits=0 max_apps={max_apps} min_headroom_GiB={minimum_headroom} max_PSI10={max_psi}', flush=True)
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for handle in handles:
            handle.close()
        if workspace is not None:
            shutil.rmtree(workspace)


if __name__ == '__main__':
    main()
