"""WORLD peers agree on the actual chunked-CE mode before model wrapping."""
import os
from pathlib import Path
import subprocess
import sys


def test_head_recompute_identity_two_rank_gloo(tmp_path):
    init = tmp_path / 'init'; init.mkdir()
    proof = tmp_path / 'proof'; proof.write_text('proof')
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ('PET_', 'TORCHELASTIC_', 'RANK', 'WORLD', 'LOCAL', 'GROUP', 'MASTER', 'ROLE', 'NODE_RANK'))}
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                'PYTHONPATH': str(Path(__file__).resolve().parents[2] / 'src')})
    for case in ('same', 'mismatch'):
        result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
            '--nproc-per-node=2', str(Path(__file__).resolve()), str(tmp_path), case], env=env,
            capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, (case, result.stdout, result.stderr)
        assert result.stdout.count('HEAD_WORLD_IDENTITY_PASS') == 2


def _rank_main():
    from datetime import timedelta
    import torch.distributed as dist
    from qwen_sft.megatron.flash_next.memory_diagnostic import verify_local_diagnostic_world
    root, case = Path(sys.argv[1]), sys.argv[2]
    dist.init_process_group('gloo', timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        enabled = not (case == 'mismatch' and rank == 1)
        try:
            values = [object()]
            assert verify_local_diagnostic_world(values, snapshot={'flash_chunked_ce_rows': 64, 'flash_head_recompute': enabled},
                                                init=root / 'init', proof=root / 'proof',
                                                output=root / 'output') is values
        except RuntimeError as exc:
            if case != 'mismatch' or 'differ across WORLD' not in str(exc):
                raise
        else:
            if case == 'mismatch':
                raise AssertionError('WORLD accepted differing head recompute modes')
        print('HEAD_WORLD_IDENTITY_PASS', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    _rank_main()
