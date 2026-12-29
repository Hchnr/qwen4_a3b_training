"""Verify EP-sharded MTP expert metadata and native torch_dist round trip."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

pytest.importorskip('megatron.core.dist_checkpointing')
from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.utils import sharded_state_dict_default

from qwen_sft.megatron.flash_next.mtp import MTPInputFusion
from qwen_sft.megatron.flash_next.mtp_decoder import MTPAdapter, MTPDecoder


class ExpertLayer(nn.Module):
    """A real sharded-state producer whose local weight differs per EP rank."""

    def __init__(self, rank, tp_group):
        super().__init__()
        self.pg_collection = SimpleNamespace(tp=tp_group)
        self.expert = nn.Module()
        self.expert.weight = nn.Parameter(torch.full((2, 3), 10.0 + rank, dtype=torch.bfloat16))
        self.called = 0

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        self.called += 1
        assert not sharded_offsets and metadata is not None
        key = prefix + 'expert.weight'
        return {key: ShardedTensor.from_rank_offsets(
            key, self.expert.weight, (0, dist.get_rank(), dist.get_world_size()), replica_id=(0, 0, 0))}


class Parent(MegatronModule):
    def __init__(self, rank, tp_group):
        super().__init__(SimpleNamespace())
        self.tp_group = tp_group
        self.mtp = MTPAdapter(MTPInputFusion(3, dtype=torch.bfloat16),
                              MTPDecoder(ExpertLayer(rank, tp_group), nn.Linear(3, 3, bias=False,
                                                                               dtype=torch.bfloat16)))
        # Dense MTP parameters are identical replicas; experts differ by rank.
        with torch.no_grad():
            for name, parameter in self.mtp.named_parameters():
                if 'expert.weight' not in name:
                    parameter.fill_(0.5)


def test_two_rank_mtp_expert_checkpoint_roundtrip(tmp_path):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'}
    for key in tuple(env):
        if key.startswith(('PET_', 'TORCHELASTIC_')) or key in {
            'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
            'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
        }:
            env.pop(key)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve()), str(tmp_path)], env=env, check=True, timeout=180)


def run(root):
    dist.init_process_group('gloo')
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        groups = [dist.new_group([i]) for i in range(world)]
        model = Parent(rank, groups[rank])
        metadata = {'dp_cp_group': dist.group.WORLD}
        state = model.sharded_state_dict(metadata=metadata)
        key = 'mtp.decoder.layers.0.expert.weight'
        shard = state[key]
        assert model.mtp.decoder.layers[0].called == 1
        assert shard.global_shape == (4, 3) and shard.global_offset == (rank * 2, 0)
        assert shard.replica_id == (0, 0, 0)
        # Reproduce the previous implementation: a plain wrapper is flattened
        # and each different rank-local expert is incorrectly labeled a replica.
        legacy = nn.Module()
        legacy.fusion = model.mtp.fusion
        legacy.decoder = model.mtp.decoder
        wrong = sharded_state_dict_default(legacy, 'mtp.', metadata=metadata, tp_group=groups[rank])[key]
        assert wrong.global_shape == (2, 3) and wrong.global_offset == (0, 0)
        assert wrong.replica_id != shard.replica_id or rank == 0
        checkpoint = root / 'torch-dist'
        if rank == 0:
            checkpoint.mkdir()
        dist.barrier()
        dist_checkpointing.save({'model': state}, checkpoint)
        restored = Parent(rank, groups[rank])
        with torch.no_grad():
            for parameter in restored.parameters():
                parameter.zero_()
        loaded = dist_checkpointing.load({'model': restored.sharded_state_dict(metadata=metadata)}, checkpoint)
        restored.load_state_dict(loaded['model'], strict=True)
        for name, expected in model.state_dict().items():
            assert torch.equal(restored.state_dict()[name], expected), name
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run(Path(sys.argv[1]))
