"""Own and reap CPU fake-module WORLD4/EP2/EDP2 adapter contracts."""
import json
import os
from pathlib import Path
import sys
import tempfile

from owner_subreaper_guard import _run_subreaped


def main():
    root = Path(__file__).resolve().parents[2]
    output = Path(tempfile.mkdtemp(prefix='flash-owner-adapter-gloo-', dir='/tmp'))
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('RANK', 'WORLD', 'LOCAL', 'GROUP', 'MASTER', 'TORCHELASTIC_',
                                  'OWNER_ADAPTER_TEST_', 'CUDA_VISIBLE_DEVICES'))}
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'PYTHONPATH': str(root / 'src') + ':' + str(root),
                'PYTHONDONTWRITEBYTECODE': '1'})
    results = {}
    modes = ('normal', 'nosave', 'unguarded', 'mismatch', 'alias', 'bad_dispatch', 'expert_bias', 'extra_state', 'edp_mismatch', 'fatal')
    for mode in modes:
        folder = output / mode
        folder.mkdir(mode=0o700)
        mode_env = {**env, 'OWNER_ADAPTER_TEST_MODE': mode, 'OWNER_ADAPTER_TEST_OUTPUT': str(folder)}
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4',
                   '--nnodes=1', '--max-restarts=0', str(root / 'tests/contract/owner_placement_tiny_adapter_worker.py')]
        code, cleanup = _run_subreaped(command, mode_env, folder / 'launcher.log', 120,
                                      grace_seconds=5, drain_seconds=15)
        if mode == 'fatal':
            correct = code != 0 and 'INJECTED_ADAPTER_RANK_2_FAILURE' in (folder / 'launcher.log').read_text()
        else:
            try:
                rows = [json.loads((folder / f'rank{rank}.json').read_text()) for rank in range(4)]
            except (OSError, ValueError):
                rows = []
            expected = [{'rank': rank, 'mode': mode,
                         'status': 'PASS' if mode == 'normal' else 'REJECTED_UNMUTATED'} for rank in range(4)]
            correct = code == 0 and rows == expected
        valid = (correct and cleanup['tree_empty_echild'] and not cleanup['timed_out']
                 and not cleanup['interrupted'] and not cleanup['health_abort'])
        results[mode] = {'pass': valid, 'exit_code': code, 'cleanup': cleanup}
        print(json.dumps({'mode': mode, **results[mode]}, sort_keys=True), flush=True)
        if not cleanup['tree_empty_echild']:
            break
    status = 'PASS' if len(results) == len(modes) and all(result['pass'] for result in results.values()) else 'FAIL'
    (output / 'summary.json').write_text(json.dumps({'status': status, 'results': results}, sort_keys=True) + '\n')
    print(json.dumps({'result': status, 'output': str(output)}, sort_keys=True), flush=True)
    return 0 if status == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
