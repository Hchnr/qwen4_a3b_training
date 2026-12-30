"""Two CPU/Gloo ranks; synthetic data only, no GPU, model or MFU claims."""
from datetime import timedelta
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths
from tools.flash_next_stage4_mfu_geometry import commit_audited_update
from tools.flash_next_stage4_no_save_replay import NoSaveReplayLoader, NoSaveReplaySession
from tools.flash_next_stage4_real_data_audit import check_pack


class Reader:
    def __init__(self, rank):
        self.rank = rank

    def read_step(self, step):
        return {'step': step, 'target_rank': self.rank, 'variant': 'B', 'training_authorized': False,
                'packs': [[{'id': i}] for i in range(3)]}

    def close(self):
        pass


def fetch(_occurrence):
    tokens = torch.arange(6).reshape(1, 6)
    return TokenBatch(tokens, tokens + 1, torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.float32),
                      torch.ones((1, 3)), torch.tensor([[1, 2, 2]]), SequenceLengths(2, 4, 1, 6))


def rank_main(rank, temp):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + str(Path(temp) / 'rendezvous'),
                            rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        for mode in ('normal', 'geometry_failure', 'audit_failure'):
            loader = NoSaveReplayLoader(Reader(rank), rank=rank, dp_size=2, variant='B', fetch=fetch,
                                        collate=lambda batches, physical: check_pack(
                                            batches, physical, precompute_mrope=False))
            session = NoSaveReplaySession(loader, dp_group=dist.group.WORLD)
            ticks = iter((1.0, 3.0))
            audit = FlashRuntimeAudit(Path(temp) / mode, 1, rank=rank, world_size=2, dp_rank=rank, dp_size=2,
                                      synchronize=lambda: None, clock=lambda: next(ticks))
            output = SimpleNamespace(ce=torch.zeros(1), mtp=torch.zeros(1), qsa_queries=(0,) * 13)
            audit.begin(1)
            session.begin_update()
            for _ in range(3):
                audit.observe(next(session), output)
            audit.end()
            if mode == 'geometry_failure' and rank == 1:
                loader.pending[0].trace['supervised_tokens'] = 999
            if mode == 'audit_failure' and rank == 1:
                def fail(*_args):
                    raise OSError('synthetic audit error')
                audit.commit = fail
            if mode == 'normal':
                payload = commit_audited_update(session, audit, optimizer_succeeded=True, router_record=None)
                assert payload['status'] == 'INCOMPLETE' and loader.iteration == 1 and not session._closed
                session.close()
            else:
                try:
                    commit_audited_update(session, audit, optimizer_succeeded=True, router_record=None)
                except RuntimeError:
                    assert session._closed and loader.iteration == int(mode == 'audit_failure')
                else:
                    raise AssertionError('peer failure did not abort all ranks')
            dist.barrier()
            if rank == 0:
                paths = list((Path(temp) / mode).rglob('*.json'))
                # An audit failure after local commit can leave a partial
                # INCOMPLETE rank artifact; never mistake it for world success.
                assert len(paths) == {'normal': 2, 'geometry_failure': 0, 'audit_failure': 1}[mode]
            dist.barrier()
        if rank == 0:
            print('WORLD2_GLOO_NORMAL_GEOMETRY_FAILURE_AUDIT_FAILURE_PASS', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only probe requires hidden GPUs')
    with tempfile.TemporaryDirectory(prefix='stage4-mfu-geometry-') as temp:
        mp.spawn(rank_main, args=(temp,), nprocs=2, join=True)
