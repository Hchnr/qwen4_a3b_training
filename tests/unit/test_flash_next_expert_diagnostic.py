from dataclasses import replace
from functools import partial
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.flash_next.expert_diagnostic import _layout_specs, _route_hook, read_placement
from qwen_sft.megatron.flash_next.memory_diagnostic import (
    MemoryDiagnostic, configure_expert_placement, forbid_checkpoint_publication,
    require_active_expert_placement,
)
from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model
from qwen_sft.train import parse_args

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml'


def artifact(path, *, ep=8, experts=512, trunk_layers=48):
    groups = [list(range(i * (experts // ep), (i + 1) * (experts // ep))) for i in range(ep)]
    mapping = {**{f'trunk.{i}': groups for i in range(trunk_layers)}, 'mtp.0': groups}
    data = json.dumps({'ep': ep, 'num_experts': experts, 'expert_mapping_hypothesis': mapping}).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_layout_sha_and_inventory_are_strict(tmp_path):
    path = tmp_path / 'layout.json'
    digest = artifact(path)
    mapping = read_placement(path, digest)
    assert len(mapping) == 49 and mapping['trunk.0'] == tuple(range(512))
    with pytest.raises(ValueError, match='SHA256'):
        read_placement(path, '0' * 64)
    bad = json.loads(path.read_text()); del bad['expert_mapping_hypothesis']['mtp.0']
    path.write_text(json.dumps(bad)); digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='inventory'):
        read_placement(path, digest)
    bad['expert_mapping_hypothesis']['mtp.0'] = bad['expert_mapping_hypothesis']['trunk.0']
    bad['expert_mapping_hypothesis']['trunk.0'][0][0] = 1
    path.write_text(json.dumps(bad)); digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='permutation'):
        read_placement(path, digest)


def test_cli_requires_explicit_guard_and_digest(tmp_path):
    args = ['--config', str(CONFIG), '--out', str(tmp_path / 'o'), '--init', str(tmp_path),
            '--diagnostic-expert-placement', str(tmp_path / 'layout')]
    with pytest.raises(SystemExit): parse_args(args)
    with pytest.raises(SystemExit): parse_args(args + ['--diagnostic-expert-placement-sha256', '0' * 64])
    parsed = parse_args(args + ['--diagnostic-expert-placement-sha256', '0' * 64,
                                '--memory-diagnostic', '--no-checkpoint', '--diagnostic-local-output'])
    assert parsed.diagnostic_expert_placement == tmp_path / 'layout'


def test_no_checkpoint_configuration_and_active_context(tmp_path, monkeypatch):
    monkeypatch.setenv('RANK', '0'); monkeypatch.setenv('LOCAL_RANK', '0'); monkeypatch.setenv('LOCAL_WORLD_SIZE', '1')
    init = tmp_path / 'init'; init.mkdir()
    proof = tmp_path / 'proof'; proof.write_text('{}')
    layout = tmp_path / 'layout.json'; digest = artifact(layout)
    args = parse_args(['--config', str(CONFIG), '--out', str(tmp_path / 'out'), '--init', str(init),
                       '--import-proof', str(proof), '--no-checkpoint', '--memory-diagnostic',
                       '--diagnostic-local-output', '--stop-after-step', '1',
                       '--diagnostic-expert-placement', str(layout), '--diagnostic-expert-placement-sha256', digest])
    policy = MemoryDiagnostic.from_args(args, load_run_settings(CONFIG))
    hook = partial(prepare_flash_next_fsdp_model, init=init, require_verified_import=True,
                   verified_import_proof=proof)
    cfg = SimpleNamespace(checkpoint=SimpleNamespace(save=None, load=None),
                          model=SimpleNamespace(pre_wrap_hooks=[hook]))
    configure_expert_placement(cfg, policy)
    assert cfg.model.pre_wrap_hooks[0].keywords['expert_placement'] == (layout, digest)
    with pytest.raises(ValueError, match='already configured'): configure_expert_placement(cfg, policy)
    for field in ('save', 'load'):
        setattr(cfg.checkpoint, field, '/tmp/not-allowed')
        with pytest.raises(ValueError, match='no-checkpoint'):
            from qwen_sft.megatron.flash_next.memory_diagnostic import _check_configured_expert_placement
            _check_configured_expert_placement(cfg, policy)
        setattr(cfg.checkpoint, field, None)
    def original(): return 'allowed'
    training = SimpleNamespace(**{name: original for name in (
        'save_checkpoint', 'save_checkpoint_and_time', 'save_grads', 'save_activations',
        'save_tokens_per_expert', 'save_dgrads')})
    dcp = SimpleNamespace(save=original, save_state_dict=original)
    callbacks = SimpleNamespace(publish_completion=original)
    with pytest.raises(ValueError, match='active guarded'):
        require_active_expert_placement((layout, digest))
    with forbid_checkpoint_publication(training, dcp, callbacks, diagnostic=policy):
        require_active_expert_placement((layout, digest))
        with pytest.raises(RuntimeError, match='forbids checkpoint'): dcp.save()
        with pytest.raises(ValueError, match='active guarded'):
            require_active_expert_placement((layout, '0' * 64))
    with pytest.raises(ValueError, match='active guarded'):
        require_active_expert_placement((layout, digest))


def test_training_entrypoint_attaches_placement_after_no_save_config(tmp_path, monkeypatch):
    from qwen_sft import train
    from qwen_sft.megatron import recipe
    from qwen_sft.megatron.flash_next import memory_diagnostic

    monkeypatch.setenv('RANK', '0'); monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setenv('LOCAL_WORLD_SIZE', '1'); monkeypatch.setenv('WORLD_SIZE', '16')
    monkeypatch.delenv('QWEN_FLASH_MFU_WINDOW', raising=False)
    monkeypatch.delenv('QWEN_FLASH_MFU_SESSION', raising=False)
    init = tmp_path / 'init'; init.mkdir()
    proof = tmp_path / 'proof'; proof.write_text('{}')
    layout = tmp_path / 'layout.json'; digest = artifact(layout)
    args = parse_args(['--config', str(CONFIG), '--out', str(tmp_path / 'out'), '--init', str(init),
                       '--import-proof', str(proof), '--no-checkpoint', '--memory-diagnostic',
                       '--diagnostic-local-output', '--stop-after-step', '1',
                       '--diagnostic-expert-placement', str(layout), '--diagnostic-expert-placement-sha256', digest])
    monkeypatch.setattr(train, 'parse_args', lambda: args)
    monkeypatch.setattr(train, '_run_snapshot', lambda *_args: {})
    monkeypatch.setattr(train, '_verify_megatron', lambda: tmp_path)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    config = SimpleNamespace(model=SimpleNamespace(pre_wrap_hooks=[]),
                             checkpoint=SimpleNamespace(save='must-be-cleared', load=None))
    monkeypatch.setattr(recipe, 'build_recipe', lambda *_args, **_kwargs: config)
    class Reached(Exception): pass
    def inspect(c, diagnostic):
        assert c is config and c.checkpoint.save is None
        assert diagnostic.expert_placement == layout and diagnostic.expert_placement_sha256 == digest
        assert len(c.model.pre_wrap_hooks) == 1  # node-local WORLD identity check remains first
        raise Reached
    monkeypatch.setattr(memory_diagnostic, 'configure_expert_placement', inspect)
    with pytest.raises(Reached): train.main()
    assert (tmp_path / 'out' / 'DIAGNOSTIC_NOT_RESUMABLE').exists()
    assert (tmp_path / 'out' / 'expert_placement.json').read_bytes() == layout.read_bytes()


def test_real_interface_shape_and_router_hook_preserve_selection():
    # Pinned Megatron MoELayer API surface: router output, config, ep_group,
    # experts.linear_fc{1,2}.get_parameter('weightN'). This fake is not TE/FSDP.
    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(4): self.register_parameter(f'weight{i}', torch.nn.Parameter(torch.ones(2, 2) * i))
    class Router(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight = torch.nn.Parameter(torch.randn(8, 2)); self.topk = 2
        def forward(self, x):
            logits = x @ self.weight.T
            ids = logits.topk(self.topk, dim=-1).indices
            mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, ids, True)
            return torch.softmax(logits.masked_fill(~mask, float('-inf')), dim=-1), mask
    moe = SimpleNamespace(config=SimpleNamespace(moe_token_dispatcher_type='alltoall', num_moe_experts=8,
                           expert_model_parallel_size=2), router=Router(), ep_group=None,
                          experts=SimpleNamespace(linear_fc1=Linear(), linear_fc2=Linear()))
    model = SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=[SimpleNamespace(mlp=moe)])),
                            mtp=SimpleNamespace(decoder=SimpleNamespace(layers=[SimpleNamespace(mlp=moe)])))
    perm = (7, 0, 6, 1, 5, 2, 4, 3)
    specs = _layout_specs(model, {'trunk.0': perm, 'mtp.0': perm}, ep=2, experts=8, trunk_layers=1, topk=2)
    assert len(specs) == 2 and len(specs[0][3][0]) == 4
    for key, invalid in [('moe_expert_capacity_factor', 1.0), ('moe_virtual_expert_load_balance', True),
                         ('moe_use_grouped_tensor', True), ('moe_router_enable_expert_bias', True)]:
        setattr(moe.config, key, invalid)
        with pytest.raises(ValueError, match='router or dispatcher'):
            _layout_specs(model, {'trunk.0': perm, 'mtp.0': perm}, ep=2, experts=8, trunk_layers=1, topk=2)
        delattr(moe.config, key)
    x = torch.randn(3, 2)
    probs, mask = moe.router(x)
    moe.router.register_buffer('_qwen_expert_placement', torch.tensor(perm), persistent=False)
    handle = moe.router.register_forward_hook(_route_hook())
    moved_probs, moved_mask = moe.router(x)
    assert torch.equal(moved_probs, probs[:, list(perm)]) and torch.equal(moved_mask, mask[:, list(perm)])
    handle.remove()


def test_pinned_megatron_real_top10_router_and_backward_on_cpu():
    # Exercise the actual pinned TopKRouter.forward/routing; only gating is
    # replaced because its pinned implementation always moves weights to CUDA.
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.moe.router import TopKRouter

    cfg = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=4,
        num_moe_experts=16, moe_router_topk=10, moe_router_load_balancing_type='none',
        moe_aux_loss_coeff=0, moe_token_dispatcher_type='alltoall', add_bias_linear=False,
        params_dtype=torch.float32, perform_initialization=False)
    pg = SimpleNamespace(tp=None, expt_tp=None, cp=SimpleNamespace(size=lambda: 1), tp_cp=None, tp_dp_cp=None)
    router = TopKRouter(cfg, pg_collection=pg)
    router.gating = lambda x: x
    perm = torch.tensor([15, 0, 14, 1, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6, 8, 7])
    init = torch.randn(5, 1, 16)
    init[0] = 1  # original semantic top-k ties are decided before permutation
    x = init.clone().requires_grad_(); probs, mask = router(x)
    probe = torch.linspace(-1, 1, 16)
    (probs * probe).sum().backward(); reference_grad = x.grad.clone()
    router.register_buffer('_qwen_expert_placement', perm, persistent=False)
    router.register_forward_hook(_route_hook())
    moved = init.clone().requires_grad_(); actual_probs, actual_mask = router(moved)
    (actual_probs * probe[perm]).sum().backward()
    assert torch.equal(actual_mask, mask[:, perm]) and torch.equal(actual_probs, probs[:, perm])
    assert torch.equal(actual_mask.sum(-1), torch.full((5,), 10))
    torch.testing.assert_close(moved.grad, reference_grad)
    assert '_qwen_expert_placement' not in router.state_dict()
