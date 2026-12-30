"""Own and reap each local CPU WORLD4 synthetic placement contract run."""
import json
import os
from pathlib import Path
import sys
import tempfile

from owner_subreaper_guard import _run_subreaped


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only runner requires hidden GPUs')
    root = Path(__file__).resolve().parents[2]
    output = Path(tempfile.mkdtemp(prefix='flash-owner-gloo-', dir='/tmp'))
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('RANK', 'WORLD', 'LOCAL', 'GROUP', 'MASTER', 'TORCHELASTIC_'))}
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'PYTHONPATH': str(root / 'src') + ':' + str(root),
                'PYTHONDONTWRITEBYTECODE': '1'})
    results = {}
    for mode in ('normal', 'fault'):
        folder = output / mode
        folder.mkdir(mode=0o700)
        mode_env = {**env, 'OWNER_TEST_MODE': mode, 'OWNER_TEST_OUTPUT': str(folder)}
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4',
               '--nnodes=1', '--max-restarts=0', str(root / 'tests/contract/owner_placement_gloo_worker.py')]
        code, cleanup = _run_subreaped(cmd, mode_env, folder / 'launcher.log', 120,
                                      grace_seconds=5, drain_seconds=15)
        log = (folder / 'launcher.log').read_text()
        if mode == 'normal':
            rows = []
            for rank in range(4):
                try:
                    rows.append(json.loads((folder / f'rank{rank}.json').read_text()))
                except (OSError, ValueError):
                    rows.append(None)
            expected = [{'rank': rank, 'status': 'PASS', 'scenarios': 3, 'arms': 3,
                         'updates_per_arm': 2, 'rtol': 1e-10, 'atol': 1e-10} for rank in range(4)]
            correct = code == 0 and rows == expected
        else:
            correct = code != 0 and 'INJECTED_RANK_2_FAILURE' in log
        valid = (correct and cleanup['tree_empty_echild'] and not cleanup['timed_out']
                 and not cleanup['interrupted'] and not cleanup['health_abort'])
        results[mode] = {'pass': valid, 'exit_code': code, 'cleanup': cleanup}
        print(json.dumps({'mode': mode, **results[mode]}, sort_keys=True), flush=True)
        if not cleanup['tree_empty_echild']:
            break
    final = {'status': 'PASS' if len(results) == 2 and all(r['pass'] for r in results.values()) else 'FAIL',
             'scope': 'synthetic CPU WORLD4 Gloo, not NCCL/MFSDP/TE/checkpoint/MFU', 'results': results}
    (output / 'summary.json').write_text(json.dumps(final, sort_keys=True) + '\n')
    print(json.dumps({'result': final['status'], 'output': str(output)}, sort_keys=True), flush=True)
    return 0 if final['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
