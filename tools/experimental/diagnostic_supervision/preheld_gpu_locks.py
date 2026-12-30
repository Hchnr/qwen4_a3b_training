"""Acquire and verify inherited, cooperative GPU lock file descriptions."""
import fcntl
import os
from pathlib import Path
import stat
import sys

PREFIXES = ('qwen-selective-gpu', 'qwen-expert-retain-gpu')


def paths(root, devices):
    return [root / f'{prefix}{index}.lock' for prefix in PREFIXES for index in sorted(devices)]


def acquire(root, devices):
    held = []
    try:
        for path in paths(root, devices):
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
            held.append(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return held
    except BaseException:
        for fd in held: os.close(fd)
        raise


def verify(root, devices, held):
    expected = paths(root, devices)
    if len(held) != len(expected) or len(set(held)) != len(held):
        raise ValueError('invalid inherited lock FD count')
    for fd, path in zip(held, expected):
        if fd < 3: raise ValueError('invalid lock FD')
        actual = os.fstat(fd); named = path.lstat()
        if not stat.S_ISREG(actual.st_mode) or not stat.S_ISREG(named.st_mode):
            raise ValueError('lock must be regular file')
        if (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino):
            raise ValueError('inherited lock file identity mismatch')
        if not os.get_inheritable(fd): raise ValueError('lock FD does not survive exec')
        # On the same open file description, reacquiring is nonblocking and
        # does not unlock. It also fails if another owner holds this file.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def main():
    raw = os.environ.get('QWEN_FLASH_SUPERVISOR_LOCK_FDS', '')
    try: held = [int(x) for x in raw.split(',') if x]
    except ValueError: raise SystemExit('invalid inherited lock FD list')
    verify(Path('/tmp'), range(8), held)
    print('PASS: 16 inherited GPU lock descriptions match the expected files')


if __name__ == '__main__':
    main()
