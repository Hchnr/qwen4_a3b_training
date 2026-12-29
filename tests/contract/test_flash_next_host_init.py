"""Scoped CPU construction for WORLD-owned BF16 Engram rows."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding')
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.core import parallel_state

from qwen_sft.megatron.flash_next.host_init import world_engram_cpu_initialization


@pytest.fixture
def group(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('bad', ['initialize', 'dtype', 'non_singleton'])
def test_rejects_invalid_owner_construction_and_restores_patch(group, bad):
    config = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=False,
                             params_dtype=torch.bfloat16, perform_initialization=False)
    if bad == 'initialize':
        config.perform_initialization = True
    elif bad == 'dtype':
        config.params_dtype = torch.float32
    before = FrozenEPNgramEmbedding.__init__
    ranks = [0, 1] if bad == 'non_singleton' else [0]
    with patch.object(parallel_state, 'get_tensor_model_parallel_group', return_value=group), \
            patch.object(dist, 'get_process_group_ranks', return_value=ranks):
        with pytest.raises(ValueError):
            with world_engram_cpu_initialization():
                FrozenEPNgramEmbedding(config, 4, 2, init_method=lambda _: None,
                                       ep_group=group, expt_dp_group=group)
    assert FrozenEPNgramEmbedding.__init__ is before
    assert not config.use_cpu_initialization


def test_requires_initialized_process_group():
    assert not dist.is_initialized()
    with pytest.raises(ValueError, match='initialized process group'):
        with world_engram_cpu_initialization():
            pass


def test_deferred_patch_still_rejects_construction_without_world():
    assert not dist.is_initialized()
    before = FrozenEPNgramEmbedding.__init__
    cfg = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=False,
                          params_dtype=torch.bfloat16, perform_initialization=False)
    with world_engram_cpu_initialization(defer_distributed_init=True):
        with pytest.raises(ValueError, match='initialized process group'):
            FrozenEPNgramEmbedding(cfg, 4, 2, init_method=lambda _: None, ep_group=None, expt_dp_group=None)
    assert FrozenEPNgramEmbedding.__init__ is before
