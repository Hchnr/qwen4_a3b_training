"""Wrap rank zero only in bounded Nsight capture; preserve the training entry."""

import os
from pathlib import Path
import sys


def command(environ, executable, probe, nsys='/usr/local/cuda/bin/nsys'):
    env = dict(environ)
    rank = int(env['RANK'])
    local_rank = int(env['LOCAL_RANK'])
    world = int(env['WORLD_SIZE'])
    if world != 16 or not 0 <= rank < world or not 0 <= local_rank < 8:
        raise ValueError('expected 16 ranks and local rank 0..7')
    if rank != 0:
        env['FLASH_PERF_NVTX'] = '0'
        return [executable, probe], env
    if local_rank != 0:
        raise ValueError('rank zero must be on local GPU zero')
    directory = Path(env['FLASH_NSYS_OUTPUT_DIR'])
    if (not directory.is_absolute() or not directory.resolve().is_relative_to('/tmp') or
            directory.is_symlink() or not directory.is_dir()):
        raise ValueError('Nsight output must be an existing node-local /tmp directory')
    stat = directory.stat()
    if stat.st_uid != os.geteuid() or stat.st_mode & 0o077:
        raise ValueError('Nsight output directory must be private and owned by this user')
    output = directory / 'rank0'
    if any(directory.glob('rank0.*')):
        raise FileExistsError('Nsight output already exists')
    env['FLASH_PERF_NVTX'] = '1'
    env['NSYS_NVTX_PROFILER_REGISTER_ONLY'] = '0'
    return [nsys, 'profile', '--trace=cuda,nvtx,nccl', '--sample=none', '--cpuctxsw=none',
            '--capture-range=nvtx', '--nvtx-capture=flash.train_step', '--capture-range-end=stop',
            '--kill=none', '--duration=75', '--wait=primary', '--discard-environment=true',
            '--export=none', '--force-overwrite=false', '--output=' + str(output), executable, probe], env


def main():
    probe = str(Path(__file__).with_name('flash_next_perf_probe.py'))
    cmd, env = command(os.environ, sys.executable, probe)
    os.execvpe(cmd[0], cmd + sys.argv[1:], env)


if __name__ == '__main__':
    main()
