"""Two-process CPU contracts for an isolated, same-membership lookup group."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_two_rank_frozen_lookup_group_and_dcp(tmp_path):
    pytest.importorskip('torch')
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'DCP_TEST_DIR': str(tmp_path / 'dcp')}
    for key in tuple(env):
        if key.startswith(('PET_', 'TORCHELASTIC_')) or key in {
            'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
            'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
        }:
            env.pop(key)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve())], env=env, check=True, timeout=120)


def run_distributed():
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from qwen_sft.megatron.ep_ngram import _prepare_lookup, trainable_lookup
    from qwen_sft.megatron.flash_next.frozen_lookup_group import install_frozen_engram_lookup_group
    from qwen_sft.megatron.host_engram import FrozenHostEngramOwner

    dist.init_process_group('gloo')
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        assert size == 2
        sentinel = dist.new_group(ranks=[0, 1], backend='gloo')
        assert dist.get_process_group_ranks(sentinel) == [0, 1]

        def make(width=3, frozen=True):
            weights = (torch.arange(4 * width).reshape(4, width) + rank * 4 * width).bfloat16()
            embedding = SimpleNamespace(ep_group=dist.group.WORLD, sharding_group=dist.group.WORLD,
                ep_size=size, ep_rank=rank, local_num_embeddings=4, global_num_embeddings=8,
                embedding_dim=width, weight=weights, _qwen_sft_frozen_engram=frozen,
                _qwen_sft_deduplicate_requests=True)
            embedding._frozen_host_engram_owner = FrozenHostEngramOwner(weights)
            return embedding

        # Disabled preserves WORLD, does not create a new group or attach state.
        baseline = make()
        native_new_group = dist.new_group
        calls = []
        def record_group(*args, **kwargs):
            calls.append((args, kwargs))
            return native_new_group(*args, **kwargs)
        dist.new_group = record_group
        assert install_frozen_engram_lookup_group(baseline) is None
        assert not calls and not hasattr(baseline, '_qwen_sft_frozen_lookup_group')

        # Single-rank option/shape/frozen failures must reach both ranks before new_group.
        for mode in ('different_option', 'different_geometry', 'one_unfrozen', 'one_bad_type'):
            embedding = make(width=2 if mode == 'different_geometry' and rank else 3,
                             frozen=not (mode == 'one_unfrozen' and rank == 1))
            enabled = (rank == 1 if mode == 'different_option' else
                       'yes' if mode == 'one_bad_type' and rank == 1 else True)
            with pytest.raises(RuntimeError, match='preflight|differs'):
                install_frozen_engram_lookup_group(embedding, enabled=enabled)
            assert not calls and not hasattr(embedding, '_qwen_sft_frozen_lookup_group')

        embedding = make()
        group = install_frozen_engram_lookup_group(embedding, enabled=True)
        assert len(calls) == 1
        assert calls[0][1] == {'ranks': [0, 1], 'backend': 'gloo'}
        assert group is not dist.group.WORLD and embedding.ep_group is dist.group.WORLD
        assert embedding.sharding_group is dist.group.WORLD
        assert dist.get_process_group_ranks(group) == [0, 1]
        assert dist.get_rank(group) == rank
        after = dist.new_group(ranks=[0, 1], backend='gloo')
        assert len(calls) == 2 and dist.get_process_group_ranks(after) == [0, 1]
        dist.new_group = native_new_group

        # DCP deliberately uses WORLD and must remain independent of the lookup group.
        before = {'value': torch.arange(4, dtype=torch.float32)}
        dcp.save(before, checkpoint_id=os.environ['DCP_TEST_DIR'], process_group=dist.group.WORLD)
        restored = {'value': torch.zeros(4)}
        dcp.load(restored, checkpoint_id=os.environ['DCP_TEST_DIR'], process_group=dist.group.WORLD)
        assert torch.equal(restored['value'], before['value'])
        assert dist.get_process_group_ranks(dist.group.WORLD) == [0, 1]

        # All three collectives use the isolated group, including prefetched counts.
        calls = []
        native_a2a = dist.all_to_all_single
        def observe(*args, **kwargs):
            calls.append(kwargs.get('group'))
            return native_a2a(*args, **kwargs)
        dist.all_to_all_single = observe
        ids = torch.tensor([[0, 7, 7, 3]] if rank == 0 else [[2, 4, 5, 2]])
        embedding._qwen_sft_prefetched_lookup = (ids, _prepare_lookup(embedding, ids.flatten(), asynchronous=True))
        actual = trainable_lookup(embedding, ids)
        expected = torch.arange(24).reshape(8, 3).bfloat16()[ids]
        assert torch.equal(actual, expected)
        assert len(calls) == 3 and all(item is group for item in calls)
        assert not actual.requires_grad
        assert embedding.ep_group is dist.group.WORLD and embedding.sharding_group is dist.group.WORLD
        dist.all_to_all_single = native_a2a
        x = torch.tensor([rank + 1]); dist.all_reduce(x, group=dist.group.WORLD)
        assert x.item() == 3
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_distributed()
