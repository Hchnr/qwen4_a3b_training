"""No-save WORLD16/EP8 static-owner research adapter.

Moves only fresh, complete, unwrapped parameters before FSDP/optimizer. It does
NOT move an existing optimizer, shard, gradient, TE extra state or checkpoint.
The caller must independently prohibit all save/resume paths. If any collective
fails after preflight, discard this ephemeral model on all ranks.
"""
from dataclasses import dataclass
from types import MethodType

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from qwen_sft.megatron.flash_next.expert_placement_reference import PlacementBook

LAYER_NAMES = tuple(f'trunk.{i}' for i in range(48)) + ('mtp.0',)
EXPERTS, EP, WORLD, TOPK = 512, 8, 16, 10


@dataclass(frozen=True)
class StaticOwnerInstallation:
    mapping_sha256: str
    ep_rank: int
    layers: int
    expert_tensors: int


class ResearchNoSaveGuard:
    """Bind this adapter to the active 3K no-save scope, not checkpoints."""
    def __init__(self, *, callback, training, dcp, callbacks_module, checkpointing, dist_checkpointing):
        self.callback, self.training, self.dcp, self.callbacks_module = callback, training, dcp, callbacks_module
        self.checkpointing, self.dist_checkpointing = checkpointing, dist_checkpointing

    def require_active(self):
        from qwen_sft.megatron.flash_next.memory_diagnostic import _no_checkpoint
        bridge = getattr(self.callback, '_no_save_research_bridge', None)
        targets = ((self.training, 'save_checkpoint'), (self.training, 'save_checkpoint_and_time'),
                   (self.training, 'save_grads'), (self.training, 'save_activations'),
                   (self.training, 'save_tokens_per_expert'), (self.training, 'save_dgrads'),
                   (self.training, 'load_checkpoint'), (self.checkpointing, 'load_checkpoint'),
                   (self.dcp, 'save'), (self.dcp, 'save_state_dict'), (self.dcp, 'load'),
                   (self.dcp, 'load_state_dict'), (self.dist_checkpointing, 'load'),
                   (self.callbacks_module, 'publish_completion'))
        if (bridge is None or not bridge.active
                or any(getattr(module, name, None) is not _no_checkpoint for module, name in targets)):
            raise RuntimeError('no-save research guard is not active')


class StaticOwnerBinding:
    """Check that wrapping has retained each installed physical dispatcher."""
    def __init__(self, installed, guard):
        self.installed, self.guard = tuple(installed), guard

    def require_active(self):
        self.guard.require_active()
        if (len(self.installed) != 49 or any(
                getattr(moe.token_dispatcher.dispatch_preprocess, '__func__', None) is not function
                for moe, function in self.installed)):
            raise RuntimeError('static expert dispatch binding changed')


def _layers(model):
    trunk = list(model.language_model.decoder.layers)
    mtp = list(model.mtp.decoder.layers)
    if len(trunk) != 48 or len(mtp) != 1:
        raise ValueError('this probe requires exactly 48 trunk layers and one MTP layer')
    return [layer.mlp for layer in trunk] + [mtp[0].mlp]


def _check_config(moe, dispatcher_type):
    cfg = moe.config
    exact = {'moe_token_dispatcher_type': 'alltoall', 'moe_megakernel_backend': None,
             'cuda_graph_impl': 'none', 'moe_expert_capacity_factor': None,
             'moe_expert_rank_capacity_factor': None, 'moe_token_dropping': False,
             'moe_router_padding_for_quantization': False, 'moe_training_matches_inference': False,
             'moe_single_grouped_weight': False, 'moe_single_grouped_bias': False,
             'add_bias_linear': False, 'moe_apply_probs_on_input': False,
             'fp8': None, 'fp4': None, 'num_moe_experts': EXPERTS,
             'expert_model_parallel_size': EP, 'moe_router_topk': TOPK,
             'params_dtype': torch.bfloat16}
    for name, expected in exact.items():
        if not hasattr(cfg, name) or getattr(cfg, name) != expected:
            raise ValueError(f'unsupported EP8 MoE configuration: {name}')
    if type(moe.token_dispatcher) is not dispatcher_type:
        raise ValueError('requires exact native all-to-all dispatcher class')
    if getattr(cfg, 'transformer_impl', None) == 'inference_optimized' or hasattr(moe, '_inference_token_dispatcher'):
        raise ValueError('inference dispatcher switching is unsupported')
    if list(moe.fwd_execution_map) != ['route', 'expert_compute', 'postprocess']:
        raise ValueError('partial or reordered MoE forward unsupported')
    if moe.num_local_experts != EXPERTS // EP:
        raise ValueError('unexpected number of local experts')
    return moe.token_dispatcher


def _weights(moe):
    result = []
    for linear in (moe.experts.linear_fc1, moe.experts.linear_fc2):
        # In the pinned TE base implementation an empty uint8 extra-state is
        # the BF16/non-FP8 case. Nonempty metadata may encode per-expert state;
        # this probe cannot remap it and must reject it before mutation.
        extras = {key: value for key, value in linear.state_dict().items() if 'extra_state' in key}
        if (len(extras) != 1 or any(not isinstance(value, torch.Tensor) or value.dtype != torch.uint8
                                    or value.numel() != 0 for value in extras.values())):
            raise ValueError('EP8 adapter requires exactly one empty BF16 TE extra state per grouped linear')
        if any(name.startswith('bias') for name, _ in linear.named_parameters(recurse=False)):
            raise ValueError('expert biases are unsupported')
        params = [linear.get_parameter(f'weight{i}') for i in range(EXPERTS // EP)]
        if (any(not isinstance(p, torch.nn.Parameter) or p.is_meta or p.grad is not None for p in params)
                or any(p.dtype != torch.bfloat16 for p in params)
                or any(p.shape != params[0].shape or p.device != params[0].device for p in params)
                or not all(p.requires_grad for p in params)):
            raise ValueError('requires equal-shaped fresh materialized BF16 expert Parameters without gradients')
        if any(isinstance(p, DTensor) or getattr(p, 'is_distributed_weight', False) for p in params):
            raise ValueError('already sharded experts are unsupported')
        result.append(params)
    return result


def _local_preflight(model, document, ep_group, edp_group, dispatcher_type, no_save, fresh_no_optimizer):
    if no_save is not True or fresh_no_optimizer is not True:
        raise ValueError('probe requires explicit no-save and fresh pre-optimizer state')
    if not dist.is_initialized() or dist.get_world_size() != WORLD:
        raise ValueError('probe requires initialized WORLD16')
    if dist.get_world_size(ep_group) != EP or dist.get_world_size(edp_group) != 2:
        raise ValueError('probe requires EP8/EDP2')
    book = PlacementBook.from_offline_document(document, expected_layers=LAYER_NAMES,
                                                expected_experts=EXPERTS, expected_ep_size=EP)
    layers = _layers(model)
    ep_rank = dist.get_rank(ep_group)
    all_parameter_ids, dispatcher_ids, shapes = [], [], []
    for moe in layers:
        dispatcher = _check_config(moe, dispatcher_type)
        if dispatcher.ep_group is not ep_group or dispatcher.ep_rank != ep_rank:
            raise ValueError('dispatcher EP group/rank mismatch')
        start = ep_rank * (EXPERTS // EP)
        if list(dispatcher.local_expert_indices) != list(range(start, start + EXPERTS // EP)):
            raise ValueError('physical owner must contain expected contiguous local slots')
        weights = _weights(moe)
        dispatcher_ids.append(id(dispatcher))
        all_parameter_ids.extend(id(parameter) for params in weights for parameter in params)
        shapes.append(tuple((tuple(params[0].shape), str(params[0].dtype), params[0].device.type)
                            for params in weights))
    if len(set(dispatcher_ids)) != len(dispatcher_ids) or len(set(all_parameter_ids)) != len(all_parameter_ids):
        raise ValueError('shared dispatchers or expert Parameters are unsupported')
    meta = {'world_rank': dist.get_rank(), 'ep_rank': ep_rank,
            'ep_members': tuple(dist.get_process_group_ranks(ep_group)),
            'edp_members': tuple(dist.get_process_group_ranks(edp_group)),
            'mapping': book.mapping_sha256, 'shapes': tuple(shapes)}
    return book, layers, ep_rank, meta


def _check_world_metadata(records):
    if len(records) != WORLD or {row['world_rank'] for row in records} != set(range(WORLD)):
        raise ValueError('incomplete WORLD owner metadata')
    by_rank = {row['world_rank']: row for row in records}
    if len({row['mapping'] for row in records}) != 1 or len({row['shapes'] for row in records}) != 1:
        raise ValueError('mapping or expert layouts differ across WORLD')
    for row in records:
        rank, ep, edp = row['world_rank'], row['ep_members'], row['edp_members']
        if (len(ep) != EP or len(edp) != 2 or len(set(ep)) != EP or len(set(edp)) != 2
                or rank not in ep or rank not in edp or set(ep) & set(edp) != {rank}
                or row['ep_rank'] not in range(EP) or ep[row['ep_rank']] != rank):
            raise ValueError('EP/EDP process groups are not a valid Cartesian topology')
        if any(by_rank[member]['ep_members'] != ep for member in ep):
            raise ValueError('EP membership/order disagreement')
        if any(by_rank[member]['edp_members'] != edp for member in edp):
            raise ValueError('EDP membership/order disagreement')
        if any(by_rank[member]['ep_rank'] != row['ep_rank'] for member in edp):
            raise ValueError('EDP replicas disagree on EP owner coordinate')


def _wrap_dispatch(moe, placement, dispatcher_type, checkpoint_guard):
    dispatcher = moe.token_dispatcher
    original = dispatcher.dispatch_preprocess
    device = _weights(moe)[0][0].device
    order = torch.tensor(placement.logical_by_physical, dtype=torch.long, device=device)

    def dispatch_preprocess(self, hidden_states, routing_map, probs):
        checkpoint_guard.require_active()
        _check_config(moe, dispatcher_type)
        if (routing_map.dtype != torch.bool or routing_map.ndim != 2 or probs.ndim != 2
                or routing_map.shape != probs.shape or routing_map.shape[1] != EXPERTS
                or routing_map.device != order.device or probs.device != order.device):
            raise ValueError('requires dense device-local logical probabilities and boolean map')
        return original(hidden_states, routing_map.index_select(1, order), probs.index_select(1, order))

    dispatcher.dispatch_preprocess = MethodType(dispatch_preprocess, dispatcher)
    return dispatch_preprocess


def _transfer_plan(placement, ep_rank):
    """Derive source-ordered all-to-all rows from the full bijective map."""
    per_rank = placement.experts_per_rank
    inverse = placement.physical_by_logical
    if placement.experts != EXPERTS or placement.ep_size != EP or not 0 <= ep_rank < EP:
        raise ValueError('placement geometry mismatch')
    old_ids = range(ep_rank * per_rank, (ep_rank + 1) * per_rank)
    sends = [sorted((logical for logical in old_ids if inverse[logical] // per_rank == peer),
                    key=lambda logical: inverse[logical]) for peer in range(EP)]
    receives = [sorted((logical for logical in range(peer * per_rank, (peer + 1) * per_rank)
                        if inverse[logical] // per_rank == ep_rank),
                       key=lambda logical: inverse[logical]) for peer in range(EP)]
    if sum(map(len, sends)) != per_rank or sum(map(len, receives)) != per_rank:
        raise ValueError('transfer does not cover all local experts')
    received = [logical for group in receives for logical in group]
    if sorted(received) != sorted(placement.logical_ids_for_rank(ep_rank)):
        raise ValueError('transfer destination coverage mismatch')
    return sends, receives


@torch.no_grad()
def _redistribute(parameters, placement, ep_group, edp_group, ep_rank):
    sends, receives = _transfer_plan(placement, ep_rank)
    per_rank = EXPERTS // EP
    old_ids = [id(parameter) for parameter in parameters]
    send_order = [logical - ep_rank * per_rank for group in sends for logical in group]
    send = torch.stack([parameters[index].detach() for index in send_order]).contiguous()
    received = torch.empty_like(send)
    elements = parameters[0].numel()
    dist.all_to_all_single(received.view(-1), send.view(-1),
                           output_split_sizes=[len(group) * elements for group in receives],
                           input_split_sizes=[len(group) * elements for group in sends], group=ep_group)
    logical_received = [logical for group in receives for logical in group]
    positions = {logical: index for index, logical in enumerate(logical_received)}
    wanted = placement.logical_ids_for_rank(ep_rank)
    for parameter, logical in zip(parameters, wanted, strict=True):
        parameter.copy_(received[positions[logical]])
    if [id(parameter) for parameter in parameters] != old_ids:
        raise RuntimeError('Parameter identities changed during redistribution')
    result = torch.stack([parameter.detach() for parameter in parameters]).contiguous()
    peers = [torch.empty_like(result) for _ in range(2)]
    dist.all_gather(peers, result, group=edp_group)
    local_error = None if torch.equal(peers[0], peers[1]) else 'EDP replica mismatch after redistribution'
    order = torch.tensor([positions[logical] for logical in wanted], dtype=torch.long, device=received.device)
    if not torch.equal(result, received.index_select(0, order)):
        local_error = 'redistributed expert differs from received logical source'
    errors = [None] * WORLD
    dist.all_gather_object(errors, local_error)
    if any(error is not None for error in errors):
        raise RuntimeError('WORLD owner redistribution failed; all ranks must discard the model')


@torch.no_grad()
def _precheck_edp_replicas(layers, edp_group):
    """Finish all local comparisons, then reject WORLD before any mutation."""
    bad = False
    for moe in layers:
        for params in _weights(moe):
            local = torch.stack([parameter.detach() for parameter in params]).contiguous()
            peers = [torch.empty_like(local) for _ in range(2)]
            dist.all_gather(peers, local, group=edp_group)
            bad = bad or not torch.equal(peers[0], peers[1])
    states = [None] * WORLD
    dist.all_gather_object(states, bad)
    if any(states):
        raise RuntimeError('WORLD EDP replica preflight mismatch; no model mutation')


def install_static_owner(model, document, *, ep_group, edp_group, dispatcher_type,
                              checkpoint_guard=None, no_save=False, fresh_no_optimizer=False):
    """Install only in a throwaway unwrapped no-save WORLD16 EP8 research adapter.

    A complete checkpoint/optimizer mapper is intentionally not implemented.
    Global preflight is fail-closed; failures after weight movement require all
    ranks to abandon the model, not continue or save partial state.
    """
    if not dist.is_initialized():
        raise ValueError('initialized process group required')
    error, result = None, None
    try:
        if not isinstance(checkpoint_guard, ResearchNoSaveGuard):
            raise ValueError('active no-save research guard required')
        checkpoint_guard.require_active()
        result = _local_preflight(model, document, ep_group, edp_group, dispatcher_type,
                                  no_save, fresh_no_optimizer)
        if getattr(model, '_static_owner_ep8_installed', False):
            raise ValueError('EP8 adapter already installed')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    local = (error, result[3] if result is not None else None)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    if any(item[0] is not None for item in gathered):
        raise RuntimeError('WORLD EP8 owner preflight failed; no model mutation')
    try:
        _check_world_metadata([item[1] for item in gathered])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError('WORLD EP8 owner metadata mismatch; no model mutation') from exc
    book, layers, ep_rank, _meta = result
    _precheck_edp_replicas(layers, edp_group)
    for moe, placement in zip(layers, book.placements, strict=True):
        for params in _weights(moe):
            _redistribute(params, placement, ep_group, edp_group, ep_rank)
    installed = [(moe, _wrap_dispatch(moe, placement, dispatcher_type, checkpoint_guard))
                 for moe, placement in zip(layers, book.placements, strict=True)]
    model._static_owner_ep8_binding = StaticOwnerBinding(installed, checkpoint_guard)
    model._static_owner_ep8_binding.require_active()
    model._static_owner_ep8_installed = True
    return StaticOwnerInstallation(book.mapping_sha256, ep_rank, len(layers), len(layers) * 2 * (EXPERTS // EP))
