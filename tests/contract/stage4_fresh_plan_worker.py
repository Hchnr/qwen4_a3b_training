"""WORLD2/Gloo synthetic preparation succeeds or fails on every rank."""
from datetime import timedelta
from pathlib import Path
import sys

import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'unit'))
from test_stage4_fresh_plan import sources
from tools.flash_next_stage4_fresh_plan import (NodePreparationMetrics, _coordinated_node_preparation,
                                                build_fresh_node)
from dataclasses import replace


def main():
    dist.init_process_group('gloo', timeout=timedelta(seconds=30))
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    group0 = dist.new_group([0])
    group1 = dist.new_group([1])
    for case in ('success', 'local_failure', 'fingerprint_mismatch', 'wrong_group'):
        def prepare():
            if case == 'local_failure' and rank == 1:
                raise RuntimeError('sensitive source detail')
            rows = list(sources())
            if case == 'fingerprint_mismatch' and rank == 1:
                sample = rows[0].samples[0]
                sample = replace(sample, trace={**sample.trace, 'private_test_field': 'changed'})
                rows[0] = replace(rows[0], samples=(sample, *rows[0].samples[1:]))
            return build_fresh_node(tuple(rows), node=0, iteration=1), NodePreparationMetrics((1,) * 8, (1,) * 8, 1)
        group = (group0 if rank == 0 else group1) if case == 'wrong_group' else dist.group.WORLD
        try:
            plan, _ = _coordinated_node_preparation(prepare, node_group=group, world_size=2, node_size=2)
        except RuntimeError as exc:
            assert str(exc) == 'research node preparation rejected on WORLD'
            assert case != 'success'
        else:
            assert case == 'success' and plan.node == 0 and _.coordination_elapsed_ns > 0
        dist.barrier()
    if rank == 0:
        print('WORLD2 synthetic node preparation: all cases passed', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
