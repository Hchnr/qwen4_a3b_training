"""Fail closed before unwrapped Flash-Next DCP loading or Host Engram setup."""

import os
from pathlib import Path
import subprocess
import sys
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding')
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

from qwen_sft.megatron.ep_ngram import trainable_lookup
from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model


@pytest.fixture
def group(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def make_model(owner_group):
    cfg = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=True,
                          params_dtype=torch.bfloat16, perform_initialization=False)
    embedding = FrozenEPNgramEmbedding(cfg, 4, 2, init_method=lambda _: None,
                                       ep_group=dist.group.WORLD, expt_dp_group=owner_group)
    embedding.weight.requires_grad_(True)
    embedding.forward = MethodType(trainable_lookup, embedding)
    embedding._qwen_sft_flash_next_enabled = True
    model = torch.nn.Module()
    model.embedding = embedding
    return model, embedding


def test_validated_model_delegates_with_full_host_engram_contract(group, monkeypatch):
    from qwen_sft.megatron import fsdp

    model, _ = make_model(group)
    calls = []
    monkeypatch.setattr(fsdp, 'prepare_fsdp_model', lambda models, **kw: calls.append((models, kw)) or models)
    assert prepare_flash_next_fsdp_model([model], init='checkpoint') == [model]
    assert calls == [([model], {'init': 'checkpoint', 'has_engram': True,
                               'trainable_engram': True, 'host_engram': True})]


def test_production_fresh_import_is_blocked_until_verifier_exists(group, monkeypatch):
    from qwen_sft.megatron import fsdp

    model, _ = make_model(group)
    monkeypatch.setattr(fsdp, 'prepare_fsdp_model', lambda *_a, **_kw: pytest.fail('load must not begin'))
    with pytest.raises(RuntimeError, match='verification gate is not implemented'):
        prepare_flash_next_fsdp_model([model], init='unverified', require_verified_import=True)


def test_verified_import_gate_does_not_block_native_resume(group, monkeypatch):
    from qwen_sft.megatron import fsdp

    model, _ = make_model(group)
    calls = []
    monkeypatch.setattr(fsdp, 'prepare_fsdp_model', lambda models, **kw: calls.append(kw) or models)
    assert prepare_flash_next_fsdp_model([model], init=None, require_verified_import=True) == [model]
    assert calls[0]['init'] is None


@pytest.mark.parametrize('actual,expected,dedup,ok', [
    (False, False, False, True), (True, True, True, True),
    (False, True, True, False), (True, False, True, False), (True, True, False, False),
])
def test_pre_wrap_checks_stable_reduction_mode(group, monkeypatch, actual, expected, dedup, ok):
    from qwen_sft.megatron import fsdp

    model, embedding = make_model(group)
    embedding._qwen_sft_stable_dedup_backward = actual
    embedding._qwen_sft_deduplicate_requests = dedup
    calls = []
    monkeypatch.setattr(fsdp, 'prepare_fsdp_model', lambda models, **kw: calls.append(kw) or models)
    if ok:
        assert prepare_flash_next_fsdp_model([model], init=None, expected_stable_engram_reduction=expected) == [model]
        assert len(calls) == 1
    else:
        with pytest.raises(ValueError, match='stable'):
            prepare_flash_next_fsdp_model([model], init=None, expected_stable_engram_reduction=expected)
        assert not calls and not hasattr(embedding, '_host_engram_owner')


@pytest.mark.parametrize('bad', ['meta_parameter', 'meta_buffer', 'non_world', 'frozen', 'disabled',
                                  'wrong_world', 'wrong_geometry'])
def test_preflight_failure_does_not_begin_checkpoint_load(group, monkeypatch, bad):
    from qwen_sft.megatron import fsdp

    model, embedding = make_model(group)
    if bad == 'meta_parameter':
        model.unmaterialized = torch.nn.Parameter(torch.empty(1, device='meta'))
    elif bad == 'meta_buffer':
        model.register_buffer('unmaterialized', torch.empty(1, device='meta'))
    elif bad == 'non_world':
        embedding.ep_group = dist.new_group([0])
    elif bad == 'frozen':
        embedding.weight.requires_grad_(False)
    elif bad == 'disabled':
        embedding._qwen_sft_flash_next_enabled = False
    monkeypatch.setattr(fsdp, 'prepare_fsdp_model', lambda *_a, **_kw: pytest.fail('load must not begin'))
    constraints = ({'expected_world_size': 16} if bad == 'wrong_world' else
                   {'expected_engram_geometry': (9, 2)} if bad == 'wrong_geometry' else {})
    with pytest.raises((ValueError, RuntimeError)):
        prepare_flash_next_fsdp_model([model], init='unused', **constraints)
    assert isinstance(embedding.weight, torch.nn.Parameter)
    assert not hasattr(embedding, '_host_engram_owner')


def test_two_rank_meta_failure_aborts_both_before_loading():
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'}
    for key in tuple(env):
        if key.startswith(('PET_', 'TORCHELASTIC_')) or key in {
            'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
            'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
        }:
            env.pop(key)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve())], env=env, check=True, timeout=180)


def run_distributed():
    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        owner_groups = [dist.new_group([i]) for i in range(dist.get_world_size())]
        model, embedding = make_model(owner_groups[rank])
        if rank == 1:
            model.unmaterialized = torch.nn.Parameter(torch.empty(1, device='meta'))
        message = 'requires materialized' if rank == 1 else 'preflight failed on another rank'
        with pytest.raises(RuntimeError, match=message):
            prepare_flash_next_fsdp_model([model], init='unused')
        assert isinstance(embedding.weight, torch.nn.Parameter)
        assert not hasattr(embedding, '_host_engram_owner')
        clean, clean_embedding = make_model(owner_groups[rank])
        clean_embedding._qwen_sft_stable_dedup_backward = rank == 1
        clean_embedding._qwen_sft_deduplicate_requests = True
        message = 'stable reduction differs' if rank == 1 else 'preflight failed on another rank'
        with pytest.raises((RuntimeError, ValueError), match=message):
            prepare_flash_next_fsdp_model([clean], init=None, expected_stable_engram_reduction=False)
        assert not hasattr(clean_embedding, '_host_engram_owner')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_distributed()
