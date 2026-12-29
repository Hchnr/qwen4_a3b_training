"""CPU/Gloo checks of the synthetic gate's all-rank reporting contract."""
import ast
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTAL = ROOT / 'tests/experimental'


def extracted(path, names):
    parsed = ast.parse(path.read_text())
    body = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in body} == set(names)
    return compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec')


def test_runner_requires_both_distinct_ranks_and_matching_case():
    scope = {}
    exec(extracted(EXPERIMENTAL / 'flash_native4k_head_gate_runner.py', {'reports_valid', 'reports_complete'}), scope)
    valid = scope['reports_valid']
    reports = [{'rank': i, 'world': 2, 'case': 'mixed', 'status': 'BARRIER_RETURNED', 'global_pass': True, 'local_pass': True} for i in range(2)]
    assert valid(reports, 'mixed')
    assert not valid(reports[:1], 'mixed')
    assert not valid([reports[0], reports[0]], 'mixed')
    assert not valid(reports, 'fallback_empty')
    assert not valid([reports[0], {**reports[1], 'status': 'LOCAL_COMPARISONS_OK'}], 'mixed')
    failed = [{**reports[0], 'local_pass': False, 'global_pass': False},
              {**reports[1], 'global_pass': False}]
    assert scope['reports_complete'](failed, 'mixed') and not valid(failed, 'mixed')
    assert not scope['reports_complete']([reports[0], failed[1]], 'mixed')


@pytest.mark.parametrize('delayed_rank', [-1, 0, 1])
def test_consensus_never_creates_pass_when_a_rank_is_missing(tmp_path, delayed_rank):
    # Extract and run the exact harness helper without importing Megatron or CUDA.
    source = EXPERIMENTAL / 'flash_native4k_head_fsdp_contract.py'
    worker = tmp_path / 'worker.py'
    worker.write_text('''import ast, json, os, sys, time\nfrom pathlib import Path\nfrom datetime import timedelta\nimport torch.distributed as dist\nsrc=Path(sys.argv[1]); output=Path(sys.argv[2]); delayed=int(sys.argv[3])\nbody=[n for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in ("stage", "complete_consensus")]\nexec(compile(ast.Module(body=body,type_ignores=[]),str(src),"exec"),globals())\nrank=int(os.environ["RANK"])\ndist.init_process_group("gloo",timeout=timedelta(seconds=10))\ntry:\n if delayed==rank: time.sleep(5)\n complete_consensus(dist.group.WORLD, output, {"rank":rank,"world":2,"case":"mixed","status":"LOCAL_COMPARISONS_OK"}, rank, timeout_seconds=2)\nfinally:\n dist.destroy_process_group()\n''')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    result = subprocess.run(
        [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--node-rank=0', '--nproc-per-node=2',
         '--master-addr=127.0.0.1', f'--master-port={port}', str(worker), str(source), str(tmp_path / 'out'),
         str(delayed_rank)],
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'},
        capture_output=True, text=True, timeout=30,
    )
    passes = list((tmp_path / 'out').glob('rank[01].json'))
    locals_ = list((tmp_path / 'out').glob('rank*.local.json'))
    if delayed_rank >= 0:
        assert result.returncode != 0, result.stdout + result.stderr
        assert len(passes) < 2
        assert any(json.loads(p.read_text())['status'] == 'LOCAL_COMPARISONS_OK' for p in locals_)
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(passes) == len(locals_) == 2
        assert all(json.loads(p.read_text())['status'] == 'BARRIER_RETURNED' for p in passes)


def test_cpu_comparisons_check_real_head_shard_dimensions_and_masks():
    import torch

    # Exercise the exact comparison loop with synthetic CPU tensors matching the
    # prior gate's 4K sequence and the 32,768 x 128 head sharded over two ranks.
    scope = {'torch': torch, 'os': os, 'stage': lambda *_: None}
    exec(extracted(EXPERIMENTAL / 'flash_native4k_head_fsdp_contract.py',
                   {'tensor_stats', 'compare_outputs'}), scope)
    torch.set_num_threads(2)
    def sample():
        result = {name: torch.zeros(()) for name in ('total', 'step', 'norm', 'clip')}
        result.update({name: torch.zeros((1, 4096)) for name in ('ce', 'mtp_ce')})
        result.update({name: torch.zeros((4096, 1, 128)) for name in ('main_grad', 'mtp_grad')})
        result.update({name: torch.zeros((32768 * 128 // 2,))
                       for name in ('weight_grad', 'weight', 'master', 'm', 'v')})
        return result
    mask = torch.zeros((1, 4096), dtype=torch.bool)
    mask[:, 1:3072:2] = True
    baseline, candidate = sample(), sample()
    # Non-supervised output-head values are immaterial by design.
    candidate['ce'][0, 0] = 1000
    assert scope['compare_outputs'](baseline, candidate, mask, mask, 0)['ce']['max_abs'] == 0
    baseline, candidate = sample(), sample()
    candidate['main_grad'][0, 0, 0] = 1e-4
    assert not scope['compare_outputs'](baseline, candidate, mask, mask, 0)['main_grad']['passed']
    baseline, candidate = sample(), sample()
    candidate['weight_grad'][0] = 1e-8
    assert not scope['compare_outputs'](baseline, candidate, mask, mask, 0)['weight_grad']['passed']


def test_bf16_ulp_statistics_and_original_tolerance():
    import torch
    scope = {'torch': torch}
    exec(extracted(EXPERIMENTAL / 'flash_native4k_head_fsdp_contract.py', {'tensor_stats'}), scope)
    reference = torch.tensor([0.0308837890625, 0., float('nan')], dtype=torch.bfloat16)
    candidate = torch.tensor([0.031005859375, 0., 0.], dtype=torch.bfloat16)
    result = scope['tensor_stats'](reference, candidate, rtol=1e-5, atol=1e-5)
    assert result['original_tolerance_mismatches'] == 2
    assert result['nonfinite_reference'] == 1 and not result['passed']
    result = scope['tensor_stats'](reference[:2], candidate[:2], rtol=1e-5, atol=1e-5)
    assert result['original_tolerance_mismatches'] == 1
    assert result['bf16_ulps'] == {'zero': 1, 'one': 1, 'more_than_one': 0, 'max': 1}
    assert result['relative_l2'] > 0 and not result['passed']
    with pytest.raises(AssertionError):
        torch.testing.assert_close(reference[:2], candidate[:2], rtol=1e-5, atol=1e-5)


def test_numerical_failure_is_reported_by_both_ranks(tmp_path):
    source = EXPERIMENTAL / 'flash_native4k_head_fsdp_contract.py'
    worker = tmp_path / 'failure_vote_worker.py'
    worker.write_text('''import ast, json, os, sys, time\nfrom pathlib import Path\nfrom datetime import timedelta\nimport torch\nimport torch.distributed as dist\nsrc=Path(sys.argv[1]); output=Path(sys.argv[2])\nbody=[n for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in ("stage", "complete_consensus")]\nexec(compile(ast.Module(body=body,type_ignores=[]),str(src),"exec"),globals())\nrank=int(os.environ["RANK"])\ndist.init_process_group("gloo",timeout=timedelta(seconds=10))\ntry:\n local_pass = rank != 0\n vote = torch.tensor([int(local_pass)],dtype=torch.int32)\n dist.all_reduce(vote, op=dist.ReduceOp.MIN)\n complete_consensus(dist.group.WORLD, output, {"rank":rank,"world":2,"case":"mixed","status":"LOCAL_COMPARISONS_DONE","local_pass":local_pass,"global_pass":bool(vote.item())}, rank, timeout_seconds=3)\nfinally:\n dist.destroy_process_group()\nif not vote.item(): sys.exit(3)\n''')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    result = subprocess.run(
        [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--node-rank=0', '--nproc-per-node=2',
         '--master-addr=127.0.0.1', f'--master-port={port}', str(worker), str(source), str(tmp_path / 'out')],
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    reports = [json.loads((tmp_path / f'out/rank{rank}.json').read_text()) for rank in (0, 1)]
    assert [r['local_pass'] for r in reports] == [False, True]
    assert all(r['global_pass'] is False for r in reports)
    scope = {}
    exec(extracted(EXPERIMENTAL / 'flash_native4k_head_gate_runner.py', {'reports_valid', 'reports_complete'}), scope)
    assert scope['reports_complete'](reports, 'mixed')
    assert not scope['reports_valid'](reports, 'mixed')
