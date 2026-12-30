"""Opt-in diagnostic for replacing selected whole-layer replays with MoE replay.

This module is deliberately not wired into the normal recipe.  A diagnostic
may call ``install_selective_moe`` *after* ``enable_flash_next_recompute`` and
before FSDP wrapping, with the same indices in both arms.  The baseline uses
``mode='full'``; the candidate uses ``mode='moe'``.  Both arms use identical
source and reporting.  This is not a production or checkpoint/resume path.

In the pinned Megatron implementation the FSDP unit collector inspects each
MoELayer's own configuration as well as its ``moe_layer_recompute`` flag.
Consequently each selected MoE receives a private shallow config copy; merely
flipping the flag while leaving ``recompute_granularity='full'`` can hide the
inner replay from that collector.  Real collector, CUDA stream, numerical,
memory and EP8/EDP2 contracts remain prerequisites to a full model experiment.
"""
from __future__ import annotations

from copy import copy
import json
from pathlib import Path
import re

import torch
import torch.distributed as dist


def _native_moe_type():
    from megatron.core.transformer.moe.moe_layer import MoELayer
    return MoELayer


def parse_indices(text: str) -> tuple[int, ...]:
    """One or four sorted, distinct zero-based layer indices; no implicit set."""
    if not isinstance(text, str) or re.fullmatch(r'(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*', text) is None:
        raise ValueError('indices must be a comma-separated sorted list')
    indices = tuple(int(item) for item in text.split(','))
    if len(indices) not in (1, 4) or tuple(sorted(set(indices))) != indices or any(i >= 48 for i in indices):
        raise ValueError('select exactly one or four unique sorted indices in 0..47')
    return indices


def _plan(model, indices, moe_type):
    """Inspect without mutation; do not guess unsupported Megatron layouts."""
    if not isinstance(indices, tuple) or len(indices) not in (1, 4):
        raise ValueError('one or four layer indices required')
    if any(type(i) is not int or i < 0 for i in indices) or tuple(sorted(set(indices))) != indices:
        raise ValueError('layer indices must be distinct, nonnegative and sorted')
    language = model.language_model
    layers = tuple(language.decoder.layers)
    config = language.config
    if (not layers or any(i >= len(layers) for i in indices)
            or any(getattr(config, name, None) != 1 for name in (
                'tensor_model_parallel_size', 'pipeline_model_parallel_size',
                'context_parallel_size', 'expert_tensor_parallel_size'))
            or getattr(config, 'fp8', None) or getattr(config, 'fp4', None)
            or getattr(config, 'overlap_moe_expert_parallel_comm', False)):
        raise ValueError('requires BF16 TP=PP=CP=ETP=1 and no MoE overlap')
    original = tuple(language.flash_checkpoint_indices)
    if (language.flash_checkpoint_fn is None or len(set(original)) != len(original)
            or any(i not in original for i in indices)):
        raise ValueError('selected layers must already use the full replay baseline')
    non_recomputable = set(language.flash_non_recomputable_indices)
    if non_recomputable.intersection(indices):
        raise ValueError('PLE and other non-recomputable layers are forbidden')
    qsa = tuple(language.flash_qsa_layer_indices)
    if (len(set(qsa)) != len(qsa)
            or any(type(i) is not int or i < 0 or i >= len(layers) for i in qsa)):
        raise ValueError('invalid QSA layer inventory')
    mtp = getattr(getattr(model, 'mtp', None), 'decoder', None)
    vision = getattr(getattr(model, 'vision_model', None), 'decoder', None)
    if (mtp is None or getattr(mtp, 'qsa_auxiliary', False) is not True
            or getattr(mtp, 'flash_checkpoint_fn', None) is None
            or vision is None or getattr(getattr(vision, 'config', None), 'recompute_granularity', None) != 'full'):
        raise ValueError('existing MTP QSA and vision replay must remain enabled')
    chosen = []
    for i in indices:
        layer = layers[i]
        moe = getattr(layer, 'mlp', None)
        if (getattr(layer, 'per_layer_embedding', None) is not None
                or getattr(layer, 'is_moe_layer', False) is not True
                or not isinstance(moe, moe_type)
                or getattr(moe, 'moe_layer_recompute', None) is not False
                or getattr(moe, 'shared_experts_recompute', None) is not False
                or getattr(moe, 'training', None) is not True
                or getattr(moe.config, 'cuda_graph_impl', None) == 'local'
                or getattr(moe.config, 'moe_megakernel_backend', None) is not None
                or getattr(moe.config, 'moe_training_matches_inference', False)
                or getattr(moe.config, 'fp8', None) or getattr(moe.config, 'fp4', None)):
            raise ValueError(f'layer {i} does not support the native BF16 MoE replay contract')
        chosen.append((i, moe))
    return language, original, qsa, tuple(chosen)


def _commit(plan, mode):
    language, original, qsa, chosen = plan
    if mode not in ('full', 'moe'):
        raise ValueError('mode must be full or moe')
    if mode == 'full':
        return lambda: None
    # Prepare every replacement before making any observable mutation.
    changes = []
    for _, moe in chosen:
        old_config = moe.config
        new_config = copy(old_config)
        new_config.recompute_granularity = 'selective'
        new_config.recompute_modules = ['moe']
        changes.append((moe, old_config, new_config))
    try:
        for moe, _, new_config in changes:
            moe.config = new_config
            moe.moe_layer_recompute = True
        selected = {i for i, _ in chosen}
        language.flash_checkpoint_indices = tuple(i for i in original if i not in selected)
        if tuple(language.flash_qsa_layer_indices) != qsa:
            raise RuntimeError('QSA inventory changed')
    except BaseException:
        language.flash_checkpoint_indices = original
        for moe, old_config, _ in changes:
            moe.config = old_config
            moe.moe_layer_recompute = False
        raise
    def undo():
        language.flash_checkpoint_indices = original
        for moe, old_config, _ in changes:
            moe.config = old_config
            moe.moe_layer_recompute = False
    return undo


def install_selective_moe(model, *, mode, indices, rank, world_size=16):
    """Collectively install or reject the diagnostic before FSDP construction."""
    if not dist.is_initialized() or dist.get_world_size() != world_size or dist.get_rank() != rank:
        raise RuntimeError('initialized matching WORLD required')
    plan = None
    error = None
    try:
        if world_size != 16 or mode not in ('full', 'moe'):
            raise ValueError('only WORLD16 full/moe diagnostic modes are supported')
        plan = _plan(model, indices, _native_moe_type())
        cfg = model.language_model.config
        if (getattr(cfg, 'params_dtype', None) is not torch.bfloat16
                or getattr(cfg, 'expert_model_parallel_size', None) != 8
                or getattr(cfg, 'moe_router_topk', None) != 10
                or getattr(cfg, 'sequence_parallel', False)
                or getattr(cfg, 'moe_expert_capacity_factor', None) is not None
                or len(plan[2]) != 12):
            raise ValueError('diagnostic requires BF16 EP8, dropless Top-10 and 12 trunk QSA layers')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    local = {'rank': rank, 'mode': mode, 'indices': indices, 'error': error,
             'full_layers': plan[1] if plan else None, 'qsa_layers': plan[2] if plan else None}
    records = [None] * world_size
    dist.all_gather_object(records, local)
    if (any(not isinstance(row, dict) or row.get('error') for row in records)
            or [row.get('rank') for row in records] != list(range(world_size))
            or any((row['mode'], row['indices'], row['full_layers'], row['qsa_layers'])
                   != (mode, indices, local['full_layers'], local['qsa_layers']) for row in records)):
        raise RuntimeError(f'selective MoE WORLD preflight failed: {records}')
    # A local installation failure must roll back successful peers as well.
    undo = None
    error = None
    try:
        undo = _commit(plan, mode)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    installs = [None] * world_size
    try:
        dist.all_gather_object(installs, error)
    except BaseException:
        if undo is not None:
            undo()
        raise
    if any(installs):
        if undo is not None:
            undo()
        raise RuntimeError(f'selective MoE WORLD installation failed: {installs}')
    return {'rank': rank, 'mode': mode, 'indices': list(indices),
            'full_layers': list(model.language_model.flash_checkpoint_indices),
            'qsa_layers': list(plan[2])}


def record_memory(out, *, mapping, step, phase):
    """Append local allocator counters at an existing caller-selected boundary.

    This deliberately does not synchronize CUDA or register graph hooks.  It is
    diagnostic instrumentation, and its overhead must be measured separately.
    """
    if (not isinstance(mapping, dict) or type(mapping.get('rank')) is not int
            or type(step) is not int or step < 0 or phase not in ('start', 'end')):
        raise ValueError('invalid rank, step or phase')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA memory instrumentation requires CUDA')
    root = Path(out).resolve(strict=True)
    if not root.is_dir() or not root.is_relative_to(Path('/tmp')):
        raise ValueError('existing local /tmp output directory required')
    device = torch.cuda.current_device()
    row = dict(mapping, step=step, phase=phase, device=device,
               allocated_bytes=torch.cuda.memory_allocated(device),
               reserved_bytes=torch.cuda.memory_reserved(device),
               peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    path = root / f'selective_moe_rank_{mapping["rank"]:05d}.jsonl'
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
    return row
