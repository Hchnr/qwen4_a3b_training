"""Opt-in no-checkpoint Flash-Next static expert placement experiment.

Not a production checkpoint format. Only the guarded fresh diagnostic may call
this after the independently verified import replay and before FSDP/optimizer.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from .expert_static_placement import (_world_preflight, redistribute_experts,
                                      remap_dense_routing, validate_permutation)


def read_placement(path, expected_sha256, *, ep=8, experts=512, trunk_layers=48):
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(c not in '0123456789abcdef' for c in expected_sha256)):
        raise ValueError('expert placement requires a lowercase SHA256 digest')
    path = Path(path)
    if not path.is_file():
        raise ValueError('expert placement file must exist and fit within 2 MiB')
    with path.open('rb') as stream:
        data = stream.read(2 * 1024 * 1024 + 1)
    if len(data) > 2 * 1024 * 1024:
        raise ValueError('expert placement file must exist and fit within 2 MiB')
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError('expert placement SHA256 differs from the explicit digest')
    value = json.loads(data)
    if not isinstance(value, dict) or value.get('ep') != ep or value.get('num_experts') != experts:
        raise ValueError('expert placement EP or expert geometry differs from the model')
    mapping = value.get('expert_mapping_hypothesis')
    names = [*(f'trunk.{i}' for i in range(trunk_layers)), 'mtp.0']
    if not isinstance(mapping, dict) or set(mapping) != set(names):
        raise ValueError('expert placement layer inventory is not complete')
    layouts = {}
    for name in names:
        groups = mapping[name]
        if (not isinstance(groups, list) or len(groups) != ep
                or any(not isinstance(group, list) or len(group) != experts // ep for group in groups)):
            raise ValueError(f'{name} expert placement has invalid rank slots')
        layouts[name] = validate_permutation([expert for group in groups for expert in group], ep_size=ep)
    return layouts


def _layout_specs(model, layouts, *, ep, experts, trunk_layers, topk):
    if len(model.language_model.decoder.layers) != trunk_layers or len(model.mtp.decoder.layers) != 1:
        raise ValueError('expert placement requires complete trunk and single MTP layer')
    layer_modules = [(f'trunk.{i}', layer.mlp) for i, layer in enumerate(model.language_model.decoder.layers)]
    layer_modules.append(('mtp.0', model.mtp.decoder.layers[0].mlp))
    specs = []
    for name, moe in layer_modules:
        config, router = moe.config, moe.router
        if (config.moe_token_dispatcher_type != 'alltoall' or config.num_moe_experts != experts
                or config.expert_model_parallel_size != ep or router.topk != topk
                or getattr(config, 'moe_expert_capacity_factor', None) is not None
                or getattr(config, 'moe_virtual_expert_load_balance', False)
                or getattr(config, 'moe_single_grouped_weight', False)
                or getattr(config, 'moe_use_grouped_tensor', False)
                or getattr(config, 'moe_router_enable_expert_bias', False)
                or getattr(config, 'moe_router_load_balancing_type', 'none') != 'none'
                or not isinstance(router, torch.nn.Module) or not isinstance(router.weight, torch.Tensor)
                or router._forward_hooks or getattr(router, '_qwen_expert_placement', None) is not None):
            raise ValueError(f'{name} router or dispatcher is unsupported')
        if len(layouts[name]) != experts:
            raise ValueError(f'{name} placement has incorrect expert count')
        groups = [[linear.get_parameter(f'weight{i}') for i in range(experts // ep)]
                  for linear in (moe.experts.linear_fc1, moe.experts.linear_fc2)]
        specs.append((name, moe, router, groups, layouts[name]))
    return specs


def _coordinated_layout_preflight(model, path, sha256, *, ep, experts, trunk_layers, topk):
    if not dist.is_initialized():
        raise ValueError('expert diagnostic requires initialized WORLD')
    try:
        if not isinstance(getattr(model, '_qwen_sft_fresh_import_replay', None), dict):
            raise ValueError('expert diagnostic requires completed verified fresh import replay')
        layouts = read_placement(path, sha256, ep=ep, experts=experts, trunk_layers=trunk_layers)
        specs = _layout_specs(model, layouts, ep=ep, experts=experts, trunk_layers=trunk_layers, topk=topk)
        identity = {'sha256': sha256, 'layers': [item[0] for item in specs]}
        error = None
    except Exception as exc:
        specs, identity, error = None, None, f'{type(exc).__name__}: {exc}'
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, {'error': error, 'identity': identity})
    if any(x['error'] for x in records):
        raise ValueError(f'expert diagnostic inventory failed: {[x["error"] for x in records]}')
    if any(x['identity'] != records[0]['identity'] for x in records):
        raise ValueError('expert placement identity differs across WORLD')
    # Complete all per-layer WORLD validations before modifying any weights.
    for name, moe, _router, groups, permutation in specs:
        _world_preflight(name, groups, permutation, moe.ep_group)
    return specs


def _route_hook():
    def hook(module, _args, output):
        if not isinstance(output, tuple) or len(output) != 2:
            raise ValueError('expert diagnostic requires router (probabilities, bool mask)')
        # The pre-wrap router weight is initially CPU; the builder moves the
        # module afterward. Read the live nonpersistent buffer rather than
        # closing over the now-stale CPU tensor from before the move.
        return remap_dense_routing(output[0], output[1], module._qwen_expert_placement)
    return hook


def install_diagnostic_placement(models, path, sha256, *, ep=8, experts=512, trunk_layers=48, topk=10):
    """Migrate verified weights and install dense route hooks before FSDP.

    The caller must enforce a fresh non-resumable no-checkpoint diagnostic and
    coordinated failure; this function intentionally does not install itself.
    On any failure abandon the whole run and original model instance.
    """
    if len(models) != 1:
        raise ValueError('expert diagnostic requires a single complete model')
    model = models[0]
    specs = _coordinated_layout_preflight(model, path, sha256, ep=ep, experts=experts,
                                          trunk_layers=trunk_layers, topk=topk)
    model._qwen_sft_expert_placement = {'sha256': sha256, 'non_resumable': True, 'status': 'migrating'}
    for name, moe, router, groups, permutation in specs:
        redistribute_experts(name, groups, permutation, ep_group=moe.ep_group)
        index = torch.tensor(permutation, dtype=torch.long, device=router.weight.device)
        router.register_buffer('_qwen_expert_placement', index, persistent=False)
        router.register_forward_hook(_route_hook())
    model._qwen_sft_expert_placement['status'] = 'installed'
    return models
