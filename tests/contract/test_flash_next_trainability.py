"""CPU structural and distributed WORLD Engram trainability contracts."""

from types import SimpleNamespace
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
from torch import nn

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.modeling.qsa')
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import PerLayerEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSAIndexer

from qwen_sft.megatron.flash_next.trainability import enable_flash_next_full_sft
from qwen_sft.megatron.ep_ngram import enable_full_sft, trainable_lookup


@pytest.fixture
def group(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def make_indexer():
    module = QSAIndexer.__new__(QSAIndexer)
    nn.Module.__init__(module)
    module.projection = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    return module


def make_model(group, owner_group=None):
    cfg = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=True,
                          params_dtype=torch.bfloat16, perform_initialization=False)
    embedding = FrozenEPNgramEmbedding(cfg, 4, 2, init_method=lambda _: None,
                                       ep_group=group, expt_dp_group=owner_group or group)
    with torch.no_grad():
        embedding.weight.copy_(torch.arange(8).reshape(4, 2)[embedding.row_start:embedding.row_end])
    ple = PerLayerEmbedding.__new__(PerLayerEmbedding)
    nn.Module.__init__(ple)
    ple.config = SimpleNamespace(ple_freeze_ngram_embeddings=True)
    ple.ple_embedding = nn.Module()
    ple.ple_embedding.ngram_embedding = embedding
    model = nn.Module()
    model.ple = ple
    model.trunk_indexer = make_indexer()
    model.mtp = nn.Module()
    model.mtp.decoder = nn.Module()
    model.mtp.decoder.qsa_auxiliary = True
    layer = nn.Module()
    layer.self_attention = nn.Module()
    layer.self_attention.indexer = make_indexer()
    model.mtp.decoder.layers = nn.ModuleList([layer])
    model.linear = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    return model, embedding, ple


def test_enables_owner_lookup_and_preserves_shared_config(group):
    model, embedding, ple = make_model(group)
    old_config = ple.config
    assert not embedding.weight.requires_grad
    assert enable_flash_next_full_sft([model], fused_wgrad=True, expected_indexers=2) == [model]
    assert ple.config is not old_config and old_config.ple_freeze_ngram_embeddings
    assert not ple.config.ple_freeze_ngram_embeddings
    assert embedding.forward.__func__ is trainable_lookup
    assert embedding._qwen_sft_fused_wgrad
    assert all(p.requires_grad for p in model.parameters())
    embedding(torch.tensor([0, 2, 2])).float().sum().backward()
    assert torch.equal(embedding.weight.grad, torch.tensor([[1, 1], [0, 0], [2, 2], [0, 0]]).bfloat16())
    with pytest.raises(RuntimeError, match='exactly once'):
        enable_flash_next_full_sft([model], expected_indexers=2)


def test_frozen_cpu_table_keeps_other_parameters_trainable_and_restores(group):
    from torch.distributed.tensor import DTensor
    from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model

    model, embedding, ple = make_model(group)
    original = embedding.weight.detach().clone()
    enable_flash_next_full_sft([model], expected_indexers=2, freeze_engram=True)
    assert not embedding.weight.requires_grad and ple.config.ple_freeze_ngram_embeddings
    prepare_flash_next_fsdp_model([model], init=None, expected_frozen_engram=True)
    assert not isinstance(embedding.weight, nn.Parameter)
    assert embedding.weight.device.type == 'cpu' and not embedding.weight.requires_grad
    assert hasattr(embedding, '_frozen_host_engram_owner') and not hasattr(embedding, '_host_engram_owner')
    owner = embedding._frozen_host_engram_owner
    assert not any(hasattr(owner, name) for name in ('master', 'gradient', 'exp_avg', 'exp_avg_sq'))
    assert all(p is not embedding.weight for p in model.parameters())
    out = model.linear(embedding(torch.tensor([0, 2, 2]))).float().sum()
    out.backward()
    assert model.linear.weight.grad is not None and embedding.weight.grad is None
    assert torch.equal(embedding.weight, original)
    state = {name: value.clone() for name, value in model.state_dict().items()}
    key = 'ple.ple_embedding.ngram_embedding.weight'
    assert isinstance(state[key], DTensor)
    embedding.weight.zero_()
    model.load_state_dict(state, strict=True)
    assert torch.equal(embedding.weight, original)
    assert embedding._frozen_host_engram_owner.checkpoint_weight is embedding.weight


def test_frozen_table_rejects_stable_backward(group):
    model, embedding, ple = make_model(group)
    embedding._qwen_sft_deduplicate_requests = True
    with pytest.raises(ValueError, match='gradient switches'):
        enable_flash_next_full_sft([model], expected_indexers=2, freeze_engram=True,
                                   stable_engram_reduction=True)
    assert not embedding.weight.requires_grad and ple.config.ple_freeze_ngram_embeddings


def test_frozen_owner_audit_detects_byte_changes_and_optimizer_aliases(group):
    from qwen_sft.megatron.callbacks import _FrozenEngramAudit
    from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model

    model, embedding, _ = make_model(group)
    enable_flash_next_full_sft([model], expected_indexers=2, freeze_engram=True)
    prepare_flash_next_fsdp_model([model], init=None, expected_frozen_engram=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    audit = _FrozenEngramAudit('ple.weight', embedding, optimizer)
    report = audit.report()
    assert report['start_sha256'] == report['end_sha256']
    assert report['global_rows'] == [0, 4] and not report['optimizer_alias_found']
    assert report['lookup_group'] == {'mode': 'world', 'world_ranks': [0], 'backend': 'gloo'}
    embedding._qwen_sft_frozen_lookup_group = dist.new_group(ranks=[0], backend='gloo')
    with pytest.raises(RuntimeError, match='lookup group changed'):
        audit.report()
    dedicated = _FrozenEngramAudit('ple.weight', embedding, optimizer)
    assert dedicated.report()['lookup_group'] == {'mode': 'dedicated', 'world_ranks': [0], 'backend': 'gloo'}
    alias = nn.Parameter(embedding.weight)
    aliased_optimizer = torch.optim.SGD([alias], lr=0.01)
    with pytest.raises(RuntimeError, match='aliases'):
        _FrozenEngramAudit('ple.weight', embedding, aliased_optimizer)
    embedding.weight[0, 0] += 1
    with pytest.raises(RuntimeError, match='bytes changed'):
        dedicated.report()


def test_frozen_audit_checkpoint_requires_exact_restored_bytes(group, tmp_path, monkeypatch):
    from qwen_sft.megatron import callbacks
    from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model

    model, embedding, _ = make_model(group)
    enable_flash_next_full_sft([model], expected_indexers=2, freeze_engram=True)
    prepare_flash_next_fsdp_model([model], init=None, expected_frozen_engram=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = SimpleNamespace(dp_rank=0, dp_size=1, grad_accumulation=1, save_state=lambda: {'iteration': 0})
    runtime = SimpleNamespace(loader=loader)
    context = SimpleNamespace(model=[model], optimizer=optimizer,
                              train_state=SimpleNamespace(iteration=0), durable_iteration=0)
    monkeypatch.setattr(callbacks, 'publish_completion', lambda *args, **kwargs: None)
    cb = callbacks.ActionTrainCallback(runtime, tmp_path, None, expect_frozen_engram=True)
    cb.on_train_start(context)
    require_group = callbacks.ActionTrainCallback(runtime, tmp_path, None, expect_frozen_engram=True,
                                                  expect_dedicated_frozen_lookup_group=True)
    with pytest.raises(RuntimeError, match='requires its dedicated lookup group'):
        require_group.on_train_start(context)
    cb.trace.touch()
    cb.on_checkpoint_saved(context)
    cb.on_train_end(context)
    report = tmp_path / 'frozen_engram/iter_0000000/dp_rank_00000.json'
    assert report.is_file()
    restored = callbacks.ActionTrainCallback(runtime, tmp_path, 0, expect_frozen_engram=True)
    restored.on_train_start(context)
    embedding._qwen_sft_frozen_lookup_group = dist.new_group(ranks=[0], backend='gloo')
    changed_group = callbacks.ActionTrainCallback(runtime, tmp_path, 0, expect_frozen_engram=True,
                                                  expect_dedicated_frozen_lookup_group=True)
    with pytest.raises(RuntimeError, match='resume differs'):
        changed_group.on_train_start(context)
    del embedding._qwen_sft_frozen_lookup_group
    embedding.weight[0, 0] += 1
    corrupt = callbacks.ActionTrainCallback(runtime, tmp_path, 0, expect_frozen_engram=True)
    with pytest.raises(RuntimeError, match='resume differs'):
        corrupt.on_train_start(context)


def test_stable_reduction_is_opt_in_and_requires_deduplicated_rows(group):
    model, embedding, ple = make_model(group)
    old_forward, old_config = embedding.forward, ple.config
    with pytest.raises(ValueError, match='deduplicated WORLD rows'):
        enable_flash_next_full_sft([model], expected_indexers=2, stable_engram_reduction=True)
    assert not embedding.weight.requires_grad
    assert embedding.forward == old_forward and ple.config is old_config
    embedding._qwen_sft_deduplicate_requests = True
    enable_flash_next_full_sft([model], expected_indexers=2, stable_engram_reduction=True)
    assert embedding._qwen_sft_stable_dedup_backward is True


@pytest.mark.parametrize('bad', ['group', 'indexer_count', 'frozen_indexer', 'frozen_other',
                                  'mtp_aux', 'mtp_missing', 'ple_owner', 'dtype', 'host_owner', 'fsdp'])
def test_invalid_setup_is_rejected_before_model_mutation(group, bad):
    model, embedding, ple = make_model(group)
    expected_count = 2
    if bad == 'group':
        embedding.ep_group = dist.new_group([0])
    elif bad == 'indexer_count':
        expected_count = 3
    elif bad == 'frozen_indexer':
        model.trunk_indexer.requires_grad_(False)
    elif bad == 'frozen_other':
        model.linear.requires_grad_(False)
    elif bad == 'mtp_aux':
        model.mtp.decoder.qsa_auxiliary = False
    elif bad == 'mtp_missing':
        model.dangling_indexer = model.mtp.decoder.layers[0].self_attention.indexer
        del model.mtp.decoder.layers[0].self_attention.indexer
    elif bad == 'ple_owner':
        model.other = embedding
        ple.ple_embedding.ngram_embedding = nn.Linear(2, 2, bias=False)
    elif bad == 'dtype':
        embedding.weight = nn.Parameter(embedding.weight.float(), requires_grad=False)
    elif bad == 'host_owner':
        embedding._host_engram_owner = object()
    elif bad == 'fsdp':
        embedding.weight.__fsdp_param__ = object()
    old_config, old_forward = ple.config, embedding.forward
    with pytest.raises((ValueError, RuntimeError)):
        enable_flash_next_full_sft([model], expected_indexers=expected_count)
    assert ple.config is old_config and embedding.forward == old_forward
    assert not embedding.weight.requires_grad


def test_old_model_contract_still_requires_frozen_indexers(group):
    model, _, _ = make_model(group)
    with pytest.raises(RuntimeError, match='only the hard QSA indexers'):
        enable_full_sft([model])
    old_model, _, _ = make_model(group)
    old_model.trunk_indexer.requires_grad_(False)
    old_model.mtp.decoder.layers[0].self_attention.indexer.requires_grad_(False)
    assert enable_full_sft([old_model]) == [old_model]


def test_two_world_owners_receive_gradients():
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'}
    for key in tuple(env):
        if key.startswith(('PET_', 'TORCHELASTIC_')) or key in {
            'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
            'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
        }:
            env.pop(key)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve()), '--distributed'], env=env, check=True, timeout=180)


def run_distributed():
    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        owner_groups = [dist.new_group([i]) for i in range(dist.get_world_size())]
        model, embedding, _ = make_model(dist.group.WORLD, owner_groups[rank])
        enable_flash_next_full_sft([model], expected_indexers=2)
        output = embedding(torch.tensor([0, 2, 2]))
        assert torch.equal(output, torch.tensor([[0, 1], [4, 5], [4, 5]]).bfloat16())
        output.float().sum().backward()
        expected = [[2, 2], [0, 0]] if rank == 0 else [[4, 4], [0, 0]]
        assert torch.equal(embedding.weight.grad, torch.tensor(expected).bfloat16())

        invalid_model, invalid_embedding, invalid_ple = make_model(dist.group.WORLD, owner_groups[rank])
        if rank == 1:
            invalid_model.trunk_indexer.requires_grad_(False)
        old_config, old_forward = invalid_ple.config, invalid_embedding.forward
        message = ('all Flash-Next QSA indexers must have trainable parameters' if rank == 1
                   else 'preflight failed on another rank')
        with pytest.raises((ValueError, RuntimeError), match=message):
            enable_flash_next_full_sft([invalid_model], expected_indexers=2)
        assert not invalid_embedding.weight.requires_grad
        assert invalid_ple.config is old_config and invalid_embedding.forward == old_forward

        invalid_model, invalid_embedding, invalid_ple = make_model(dist.group.WORLD, owner_groups[rank])
        invalid_embedding._qwen_sft_deduplicate_requests = rank == 0
        old_config, old_forward = invalid_ple.config, invalid_embedding.forward
        message = ('stable Engram reduction requires fresh deduplicated WORLD rows' if rank == 1
                   else 'preflight failed on another rank')
        with pytest.raises((ValueError, RuntimeError), match=message):
            enable_flash_next_full_sft([invalid_model], expected_indexers=2, stable_engram_reduction=True)
        assert not invalid_embedding.weight.requires_grad
        assert invalid_ple.config is old_config and invalid_embedding.forward == old_forward

        invalid_model, invalid_embedding, invalid_ple = make_model(dist.group.WORLD, owner_groups[rank])
        invalid_embedding._qwen_sft_deduplicate_requests = True
        old_config, old_forward = invalid_ple.config, invalid_embedding.forward
        with pytest.raises(RuntimeError, match='differs across WORLD ranks'):
            enable_flash_next_full_sft([invalid_model], expected_indexers=2,
                                       stable_engram_reduction=(rank == 0))
        assert not invalid_embedding.weight.requires_grad
        assert invalid_ple.config is old_config and invalid_embedding.forward == old_forward

        from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model
        frozen, rows, _ = make_model(dist.group.WORLD, owner_groups[rank])
        enable_flash_next_full_sft([frozen], expected_indexers=2, freeze_engram=True)
        prepare_flash_next_fsdp_model([frozen], init=None, expected_frozen_engram=True)
        result = rows(torch.tensor([0, 2, 2]))
        assert torch.equal(result, torch.tensor([[0, 1], [4, 5], [4, 5]]).bfloat16())
        frozen.linear(result).float().sum().backward()
        assert frozen.linear.weight.grad is not None and rows.weight.grad is None
        assert not hasattr(rows, '_host_engram_owner')
        assert not hasattr(rows._frozen_host_engram_owner, 'master')

        invalid_model, invalid_embedding, invalid_ple = make_model(dist.group.WORLD, owner_groups[rank])
        old_config, old_forward = invalid_ple.config, invalid_embedding.forward
        with pytest.raises(RuntimeError, match='frozen Engram mode differs'):
            enable_flash_next_full_sft([invalid_model], expected_indexers=2, freeze_engram=(rank == 0))
        assert not invalid_embedding.weight.requires_grad
        assert invalid_ple.config is old_config and invalid_embedding.forward == old_forward
    finally:
        dist.destroy_process_group()


if __name__ == '__main__' and sys.argv[1:] == ['--distributed']:
    run_distributed()
