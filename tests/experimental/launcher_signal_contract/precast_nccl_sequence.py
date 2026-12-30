"""Run three tiny NCCL identity cases inside the outer GPU-lock supervisor."""
import os
from pathlib import Path
import subprocess
import sys
from precast_bundle_integrity import verify
from world16_extra_locks import verify as verify_outer_locks


def main():
    if len(sys.argv) != 4:
        raise ValueError('expected immutable bundle, private output and manifest SHA')
    bundle, out = map(Path, sys.argv[1:3]); expected=sys.argv[3]
    verify(bundle, expected)
    raw = os.environ.get('QWEN_FLASH_SUPERVISOR_LOCK_FDS', '')
    verify_outer_locks(Path('/tmp'), (2, 3), [int(x) for x in raw.split(',') if x])
    nvidia = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                             '--format=csv,noheader,nounits'], check=True, text=True,
                            stdout=subprocess.PIPE, timeout=10).stdout.splitlines()
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                           '--format=csv,noheader,nounits'], check=True, text=True,
                          stdout=subprocess.PIPE, timeout=10).stdout.strip()
    rows = [[int(x.strip()) for x in line.split(',')] for line in nvidia]
    if len(rows) != 8 or apps or any(mem > 3 or util for _, mem, util in rows):
        raise RuntimeError('node GPU resources changed after locks')
    runner = bundle / 'tests/experimental/launcher_signal_contract/run_contract.py'
    for name, mode, case in [('mode0', '0', 'consistent'), ('mode1', '1', 'consistent'),
                             ('mixed', '1', 'mixed')]:
        args = [sys.executable, str(runner), '--backend', 'nccl', '--devices', '2,3',
                '--precast-mode', mode, '--world-mode-case', case, '--out', str(out / name)]
        with (out / f'{name}.stdout').open('x') as stdout, (out / f'{name}.stderr').open('x') as stderr:
            result = subprocess.run(args, stdout=stdout, stderr=stderr, check=False)
        if result.returncode != 0:
            raise RuntimeError(f'{name} failed; earlier results retained')
    print('ALL_PRECAST_NCCL_CASES_COMPLETED', flush=True)


if __name__ == '__main__': main()
