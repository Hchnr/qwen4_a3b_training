"""Opt-in exec into a single-rank profiler *after* the guard's authenticated GO.

The caller must have completed rank_gate's registration and read GO before
calling this function. This helper does not launch, monitor or stop a job.
"""
import os
from pathlib import Path
import re
import sys


def exec_if_target(module, args, *, environ=None, executable=None, wrapper=None, execve=os.execve):
    env = dict(os.environ if environ is None else environ)
    mode = env.get('QWEN_FLASH_NSYS', '0')
    if mode == '0':
        return False
    if mode != '1':
        raise ValueError('QWEN_FLASH_NSYS must be 0 or 1')
    if not isinstance(module, str) or not module or not isinstance(args, list) or not all(
        isinstance(arg, str) for arg in args
    ):
        raise ValueError('profiled module and args must be strings')
    raw_rank, raw_world, raw_target = (env.get(key) for key in ('RANK', 'WORLD_SIZE', 'QWEN_FLASH_NSYS_RANK'))
    if any(not isinstance(x, str) or not re.fullmatch(r'0|[1-9][0-9]*', x)
           for x in (raw_rank, raw_world, raw_target)):
        raise ValueError('valid torchrun rank, world and profile rank required')
    rank, world, target = int(raw_rank), int(raw_world), int(raw_target)
    if not (0 <= rank < world and 0 <= target < world):
        raise ValueError('profile rank must belong to WORLD')
    if env.get('QWEN_FLASH_ADAMW_NVTX') != '1' or env.get('QWEN_FLASH_ADAMW_NVTX_RANK') != raw_target:
        raise ValueError('optimizer NVTX target must equal Nsight rank')
    session, marker = env.get('QWEN_FLASH_NSYS_SESSION', ''), env.get('QWEN_FLASH_NSYS_MARKER', '')
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{0,63}', session):
        raise ValueError('unique safe Nsight session required')
    if not Path(marker).is_absolute() or not Path(marker).is_relative_to('/tmp'):
        raise ValueError('absolute node-local marker under /tmp required')
    if rank != target:
        return False
    parent = Path(marker).parent
    if parent.resolve(strict=True) != parent or not parent.is_dir():
        raise ValueError('marker parent must be an existing canonical local directory')
    python = executable or sys.executable
    rank_wrapper = Path(wrapper) if wrapper is not None else Path(__file__).with_name('flash_next_nsys_rank_exec.py')
    nsys = env.get('QWEN_FLASH_NSYS_BIN', '/usr/local/cuda/bin/nsys')
    if not Path(python).is_absolute() or not rank_wrapper.is_absolute() or not Path(nsys).is_absolute():
        raise ValueError('absolute interpreter, wrapper and Nsight paths required')
    argv = [python, str(rank_wrapper), '--target-rank', raw_target, '--session', session,
            '--marker', marker, '--nsys', nsys, '--', python, '-m', module, *args]
    # The token was consumed by rank_gate's completed registration. Do not expose
    # it to the profiling process or to its descendant's environment.
    env.pop('GUARD_TOKEN', None)
    execve(python, argv, env)
    raise RuntimeError('execve unexpectedly returned')
