"""WORLD2/Gloo synthetic fresh-loader staging and rollback-free failure votes."""
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'unit'))
from test_stage4_callback_bridge import fetch
from test_stage4_fresh_loader import Base
from test_stage4_fresh_plan import sources
from tools.flash_next_stage4_fresh_loader import FreshNoSaveLoader
from tools.flash_next_stage4_fresh_plan import build_fresh_node
from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession


def main():
    dist.init_process_group('gloo', timeout=timedelta(seconds=30))
    rank = dist.get_rank()
    summary = {}
    with patch('tools.flash_next_stage4_fresh_loader.validate_project_action58_binding', return_value=True), \
         patch('tools.flash_next_stage4_no_save_replay._validated_reduction_device', return_value=torch.device('cpu')):
        for case in ('A', 'A_prime', 'B', 'fetch_failure', 'optimizer_failure'):
            variant = case if case in ('A', 'A_prime', 'B') else 'B'
            base = Base()
            base.dp_rank = rank
            settings = SimpleNamespace(data=SimpleNamespace(precompute_mrope=False))
            plan = build_fresh_node(sources(), node=0, iteration=1)
            loader = FreshNoSaveLoader(plan, variant=variant, base_loader=base, runtime=None,
                                       source_settings=settings, precompute_mrope=False, max_updates=1)
            session = NoSaveReplaySession(loader, dp_group=dist.group.WORLD)
            def occurrence(*_args):
                if case == 'fetch_failure' and rank == 1:
                    raise ValueError('sensitive record')
                return SimpleNamespace(batch=fetch(None))
            try:
                with patch('tools.flash_next_stage4_real_data_audit.check_occurrence', occurrence):
                    counts = session.begin_update()
                    for _ in range(loader.grad_accumulation):
                        next(session)
                    session.commit(optimizer_succeeded=(case != 'optimizer_failure' or rank != 1))
            except RuntimeError as exc:
                assert case in ('fetch_failure', 'optimizer_failure')
                assert 'sensitive record' not in str(exc)
                assert session._closed and base._closed and loader.iteration == 0
            else:
                assert case in ('A', 'A_prime', 'B') and loader.iteration == 1
                summary[case] = (counts.ce, counts.mtp, counts.qsa)
                session.close()
            dist.barrier()
    assert summary['A_prime'] == summary['B']
    if rank == 0:
        print('WORLD2 synthetic fresh loader: success and failure votes passed', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
