#!/usr/bin/env python3
"""Torchrun entrypoint: profile one chosen rank and exec the original command.

The wrapper is intended for a NEW, separately snapshotted diagnostic, never an
already-running process. Non-target ranks exec the exact same command directly.
Its marker is local to the target node and contains no command or environment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys


def proc_start(pid):
    # comm is parenthesized and may contain whitespace or ')' characters.
    text = Path(f'/proc/{pid}/stat').read_text()
    return int(text[text.rfind(')') + 2:].split()[19])


def build_command(argv, *, rank, world, target, nsys, session):
    if not argv or not argv[0] or not 0 <= rank < world or not 0 <= target < world:
        raise ValueError('invalid torchrun rank, world or command')
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{0,63}', session):
        raise ValueError('session must be a unique, safe Nsight session name')
    if not Path(nsys).is_absolute():
        raise ValueError('nsys must be an absolute executable path')
    if rank != target:
        return list(argv)
    return [nsys, 'launch', '--session-new=' + session, '--trace=cuda,nvtx,nccl',
            '--wait=primary', *argv]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-rank', type=int, required=True)
    parser.add_argument('--session', required=True)
    parser.add_argument('--marker', type=Path, required=True,
                        help='unique absolute file in node-local directory (target rank only)')
    parser.add_argument('--nsys', default='/usr/local/cuda/bin/nsys')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    a = parser.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    try:
        rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    except (KeyError, ValueError) as exc:
        raise SystemExit('torchrun RANK and WORLD_SIZE are required') from exc
    actual = build_command(command, rank=rank, world=world, target=a.target_rank,
                           nsys=a.nsys, session=a.session)
    if rank == a.target_rank:
        if not a.marker.is_absolute() or not a.marker.parent.is_dir():
            raise ValueError('marker must be absolute with an existing node-local parent')
        marker = {'schema': 1, 'session': a.session, 'target_rank': rank, 'world_size': world,
                  'pid': os.getpid(), 'ppid': os.getppid(), 'start_ticks': proc_start(os.getpid()),
                  'command_sha256': hashlib.sha256(json.dumps(command, ensure_ascii=False,
                                                separators=(',', ':')).encode()).hexdigest()}
        fd = os.open(a.marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump(marker, stream, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.execvpe(actual[0], actual, os.environ)


if __name__ == '__main__':
    main()
