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


def test_fresh_import_is_blocked_without_proof_and_source(group, monkeypatch):
    from qwen_sft.megatron import fsdp

    model, _ = make_model(group)
    monkeypatch.setattr(fsdp, 'prepare_fsdp_model', lambda *_a, **_kw: pytest.fail('load must not begin'))
    with pytest.raises(RuntimeError, match='requires proof and source'):
        prepare_flash_next_fsdp_model([model], init='unverified', require_verified_import=True)


def test_verified_fresh_path_replays_before_wrapping_and_never_loads_twice(group, monkeypatch):
    from qwen_sft.megatron import fsdp
    from qwen_sft.megatron.flash_next import fresh_replay

    model, embedding = make_model(group)
    embedding.weight.requires_grad_(False)
    embedding._qwen_sft_frozen_engram = True
    calls = []
    monkeypatch.setattr(fresh_replay, 'replay_verified_fresh_init',
                        lambda models, **kw: calls.append(('replay', models, kw)) or models)
    monkeypatch.setattr(fsdp, 'prepare_fsdp_model',
                        lambda models, **kw: calls.append(('wrap', models, kw)) or models)
    assert prepare_flash_next_fsdp_model([model], init='checkpoint', require_verified_import=True,
                                         verified_import_proof='proof', verified_import_source='source',
                                         expected_frozen_engram=True) == [model]
    assert calls[0] == ('replay', [model], {'checkpoint': 'checkpoint', 'source': 'source', 'proof_path': 'proof'})
    assert calls[1] == ('wrap', [model], {'init': None, 'has_engram': True, 'trainable_engram': False,
                                          'host_engram': False, 'frozen_host_engram': True})
    calls.clear()
    def reject(*_args, **_kwargs):
        raise ValueError('real replay mismatch')
    monkeypatch.setattr(fresh_replay, 'replay_verified_fresh_init', reject)
    with pytest.raises(ValueError, match='real replay mismatch'):
        prepare_flash_next_fsdp_model([model], init='checkpoint', require_verified_import=True,
                                       verified_import_proof='proof', verified_import_source='source',
                                       expected_frozen_engram=True)
    assert not calls and not hasattr(embedding, '_frozen_host_engram_owner')


def test_placement_requires_active_no_save_and_follows_replay_before_wrap(group, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from qwen_sft.megatron import fsdp
    from qwen_sft.megatron.flash_next import expert_diagnostic, fresh_replay
    from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic, forbid_checkpoint_publication

    model, embedding = make_model(group)
    embedding.weight.requires_grad_(False)
    embedding._qwen_sft_frozen_engram = True
    placement, digest = tmp_path / 'layout.json', 'f' * 64
    diagnostic = MemoryDiagnostic(output=tmp_path / 'out', init=tmp_path / 'init', proof=tmp_path / 'proof',
                                  stop_step=1, local_output=True, expert_placement=placement,
                                  expert_placement_sha256=digest)
    calls = []
    monkeypatch.setattr(fresh_replay, 'replay_verified_fresh_init',
                        lambda models, **kw: calls.append('replay') or models)
    monkeypatch.setattr(expert_diagnostic, 'install_diagnostic_placement',
                        lambda models, *_args: calls.append('placement') or models)
    monkeypatch.setattr(fsdp, 'prepare_fsdp_model', lambda models, **kw: calls.append('wrap') or models)
    kwargs = dict(init='checkpoint', require_verified_import=True, verified_import_proof='proof',
                  verified_import_source='source', expected_frozen_engram=True,
                  expert_placement=(placement, digest))
    with pytest.raises(ValueError, match='active guarded'):
        prepare_flash_next_fsdp_model([model], **kwargs)
    assert calls == []
    original = lambda: None
    training = SimpleNamespace(**{name: original for name in (
        'save_checkpoint', 'save_checkpoint_and_time', 'save_grads', 'save_activations',
        'save_tokens_per_expert', 'save_dgrads')})
    dcp = SimpleNamespace(save=original, save_state_dict=original)
    callback = SimpleNamespace(publish_completion=original)
    with forbid_checkpoint_publication(training, dcp, callback, diagnostic=diagnostic):
        prepare_flash_next_fsdp_model([model], **kwargs)
    assert calls == ['replay', 'placement', 'wrap']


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

        # Opt-in group is created only after all ranks pass validation and
        # leaves the WORLD ownership used by checkpointing unchanged.
        from qwen_sft.megatron import fsdp
        frozen, frozen_embedding = make_model(owner_groups[rank])
        frozen_embedding.weight.requires_grad_(False)
        frozen_embedding._qwen_sft_frozen_engram = True
        original_prepare = fsdp.prepare_fsdp_model
        calls = []
        fsdp.prepare_fsdp_model = lambda models, **kwargs: calls.append(kwargs) or models
        try:
            result = prepare_flash_next_fsdp_model([frozen], init=None, expected_frozen_engram=True,
                                                  dedicated_frozen_lookup_group=True)
        finally:
            fsdp.prepare_fsdp_model = original_prepare
        assert result == [frozen] and calls[0]['frozen_host_engram'] is True
        assert frozen_embedding.ep_group is dist.group.WORLD
        assert frozen_embedding.sharding_group is dist.group.WORLD
        assert dist.get_process_group_ranks(frozen_embedding._qwen_sft_frozen_lookup_group) == [0, 1]
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_distributed()
