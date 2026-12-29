"""Build an unwired, fail-closed guard config for the native 4K CE64 diagnostic.

This only writes configuration; it neither verifies admission nor starts a job.
The caller must independently enforce source/data admission and the rank barrier.
"""
import argparse
import json
import os
from pathlib import Path
import re

CONFIG = 'configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml'


def build(*, run, output, checkpoint, proof, node, master, port, steps, environ):
    run, output, checkpoint, proof = map(Path, (run, output, checkpoint, proof))
    if (not run.is_absolute() or not run.is_relative_to('/tmp') or run.resolve(strict=True) != run
            or not run.is_dir() or not (run / CONFIG).is_file()):
        raise ValueError('expected canonical local native4k snapshot and config')
    if (not output.is_absolute() or not output.is_relative_to('/tmp') or output.exists()
            or output.parent.resolve(strict=True) != output.parent):
        raise ValueError('expected fresh canonical local output')
    for item in (checkpoint, proof):
        if not item.is_absolute() or item.resolve(strict=True) != item:
            raise ValueError('checkpoint and proof must be canonical existing paths')
    if not proof.is_file():
        raise ValueError('proof must be a file')
    if node not in (0, 1) or not master or any(c.isspace() for c in master):
        raise ValueError('invalid node or master address')
    if not 1024 <= port <= 65529 or not 1 <= steps <= 128:
        raise ValueError('invalid port or step count')
    if (environ.get('QWEN_FLASH_CE_CHUNK_TOKENS') != '64'
            or not re.fullmatch(r'[0-9a-f]{32}', environ.get('QWEN_FLASH_FINAL_GATE_RUN_ID', ''))):
        raise ValueError('missing native4k CE64 final diagnostic identity')
    return {'qsa_mode': 'native4k-ce64', 'local_world_size': 8, 'absolute_timeout_seconds': 172800,
            'module': 'qwen_sft.train',
            'torchrun_args': ['--nnodes=2', '--nproc-per-node=8', f'--node-rank={node}',
                              f'--master-addr={master}', f'--master-port={port}', '--max-restarts=0'],
            'module_args': ['--config', str(run / CONFIG), '--out', str(output),
                            '--native-fault-diagnostics', '--init', str(checkpoint), '--import-proof', str(proof),
                            '--memory-diagnostic', '--no-checkpoint', '--stop-after-step', str(steps),
                            '--diagnostic-local-output']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'output', 'checkpoint', 'proof', 'master', 'config-output'):
        p.add_argument('--' + name, required=True)
    for name in ('node', 'port', 'steps'):
        p.add_argument('--' + name, type=int, required=True)
    a = p.parse_args()
    config = build(run=a.run, output=a.output, checkpoint=a.checkpoint, proof=a.proof, node=a.node,
                   master=a.master, port=a.port, steps=a.steps, environ=os.environ)
    path = Path(a.config_output)
    if (not path.is_absolute() or not path.is_relative_to('/tmp')
            or path.parent.resolve(strict=True) != path.parent):
        raise ValueError('guard config must be in a canonical local directory')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(config, stream, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


if __name__ == '__main__':
    main()
