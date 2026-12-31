"""Cooperative device/pair locks and idle checks for the 16-card contract."""
import fcntl
import os
from pathlib import Path
import stat
import subprocess


def lock_devices(devices, lock_root=Path('/tmp')):
    if sorted(devices) != list(range(8)):
        raise ValueError('requires exactly all eight local GPUs')
    groups = ('selective', 'expert-retain', 'flash-next', 'offset', 'overlap-world4', 'qsa')
    names = {f'qwen-{group}-gpu{device}.lock' for device in devices for group in groups}
    for first in (0, 2, 4, 6):
        for group in ('flash-next', 'qsa'):
            names.add(f'qwen-{group}-gpu{first}{first + 1}.lock')
    held = []
    try:
        for name in sorted(names):
            path = Path(lock_root) / name
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
            try:
                actual, named = os.fstat(fd), path.lstat()
                if (not stat.S_ISREG(actual.st_mode) or (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino)):
                    raise ValueError('GPU lock identity changed')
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
    def query(fields):
        return subprocess.check_output(['nvidia-smi', fields, '--format=csv,noheader,nounits'],
                                       text=True, timeout=10)
    mapping = {}
    for line in query('--query-gpu=index,uuid,memory.used').splitlines():
        index, uuid, memory = [value.strip() for value in line.split(',')]
        mapping[int(index)] = (uuid, int(memory))
    if any(index not in mapping or mapping[index][1] > 16 for index in devices):
        raise RuntimeError('target GPU missing or memory not idle')
    active = {line.split(',')[0].strip() for line in
              query('--query-compute-apps=gpu_uuid,used_gpu_memory').splitlines() if line.strip()}
    if any(mapping[index][0] in active for index in devices):
        raise RuntimeError('target GPU has an active compute application')
