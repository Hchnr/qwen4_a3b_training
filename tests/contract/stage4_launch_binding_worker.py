"""Synthetic Gloo WORLD2 coordinated fail-closed identity tests; no GPU/data."""
import copy
from datetime import timedelta
from pathlib import Path
import sys

import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'unit'))
from test_stage4_launch_binding import manifest
from tools.flash_next_stage4_launch_binding import _coordinate


def attempt(case, rank):
    declared = manifest('B')
    observed = copy.deepcopy(declared)
    node = ('a' if rank == 0 else 'b') * 64
    local_rank = 0
    verify = lambda _: True
    if rank == 1:
        if case == 'mismatch_variant':
            declared = manifest('A')
            observed = copy.deepcopy(declared)
        elif case == 'mismatch_private_identity':
            declared['source_identity'] = 'c' * 64
            observed = copy.deepcopy(declared)
        elif case == 'mismatch_timing':
            declared['timing_definition'] = 'short_audit'
            observed = copy.deepcopy(declared)
        elif case == 'bad_actual':
            observed['no_save'] = False
        elif case == 'refused_evidence':
            verify = lambda _: False
        elif case == 'missing_key':
            del declared['plan_source_proof']
            observed = copy.deepcopy(declared)
        elif case == 'wrong_local_rank':
            local_rank = 1
        elif case == 'duplicate_node':
            node = 'a' * 64
        elif case == 'evidence_exception':
            def verify(_):
                raise RuntimeError('sensitive proof detail')
    try:
        binding = _coordinate(declared, observed, verify, local_rank=local_rank, node_identity=node,
                              world_size=2, local_world_size=1)
    except RuntimeError as exc:
        assert str(exc) == 'research launch identity rejected on WORLD; do not train'
        assert case != 'success'
        return
    assert case == 'success' and binding.rank == rank and 'INCOMPLETE' in binding.status


def main():
    dist.init_process_group('gloo', timeout=timedelta(seconds=30))
    rank = dist.get_rank()
    for case in ('success', 'mismatch_variant', 'mismatch_private_identity', 'mismatch_timing',
                 'bad_actual', 'refused_evidence', 'missing_key', 'wrong_local_rank',
                 'duplicate_node', 'evidence_exception'):
        attempt(case, rank)
        dist.barrier()
    if rank == 0:
        print('WORLD2 research launch binding: all cases passed', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
