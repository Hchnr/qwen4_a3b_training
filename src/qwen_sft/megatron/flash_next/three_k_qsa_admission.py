"""Opt-in preflight primitives for a 3K QSA experiment, not a training launcher.

Every WORLD rank must call agree_world16 in the same order before forward,
including when shortcut is disabled. Only values independently read from the
live model/config may be supplied. The experiment needs separate source/data
identity proof, native offset validation, runtime observation and capacity
admission; this module supplies none of those and enables no shortcut.
"""
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .update_batch import batch_loss_counts


@dataclass(frozen=True)
class ThreeKQSAObserved:
    packed_shortcut: bool = False
    implicit_dense: bool = False
    compress_ratio: int = 4
    budget_tokens: int = 2048
    physical_tokens: int = 3072
    accumulation: int = 2
    tp: int = 1
    cp: int = 1
    force_sparse: bool = False


def _encode(observed, *, allow_aprime=False):
    if type(observed) is not ThreeKQSAObserved:
        raise ValueError('requires observed QSA configuration')
    if (type(observed.packed_shortcut) is not bool
            or type(observed.implicit_dense) is not bool
            or type(observed.force_sparse) is not bool):
        raise ValueError('QSA flags must be boolean')
    ints = (observed.compress_ratio, observed.budget_tokens,
            observed.physical_tokens, observed.accumulation, observed.tp, observed.cp)
    if any(type(value) is not int for value in ints):
        raise ValueError('QSA geometry must be integral')
    allowed = ((4, 2048, 3072, 2, 1, 1), (4, 2048, 3072, 4, 1, 1))
    if allow_aprime:
        allowed += ((4, 2048, 2048, 4, 1, 1),)
    if ints not in allowed or observed.force_sparse:
        raise ValueError('unsupported QSA geometry or forced sparse')
    return (int(observed.packed_shortcut), int(observed.implicit_dense),
            *ints, int(observed.force_sparse))


def _agree_world16(observed, *, group, device, allow_aprime):
    """Synchronize observed mode and geometry across all 16 WORLD ranks.

    This must be entered on every rank, even for the default-off mode. It
    rejects invalid input on any rank collectively. It must not be called from
    a rank-dependent branch; proof of identical call order remains external.
    """
    if not dist.is_initialized() or dist.get_world_size() != 16 or group is not dist.group.WORLD:
        raise ValueError('requires initialized canonical WORLD16 group')
    if dist.get_world_size(group) != 16 or dist.get_rank(group) != dist.get_rank():
        raise ValueError('WORLD rank mapping mismatch')
    device = torch.device(device)
    backend = dist.get_backend(group)
    if backend == 'gloo':
        if device.type != 'cpu' or device.index is not None:
            raise ValueError('Gloo agreement requires CPU')
    elif backend == 'nccl':
        if (device.type != 'cuda' or device.index is None or not torch.cuda.is_available()
                or device.index != torch.cuda.current_device()):
            raise ValueError('NCCL agreement requires current CUDA device')
    else:
        raise ValueError('unsupported WORLD backend')
    try:
        payload = _encode(observed, allow_aprime=allow_aprime)
        failure = 0
    except (TypeError, ValueError, AttributeError):
        payload, failure = (0,) * 9, 1
    local = torch.tensor((failure, *payload), dtype=torch.int64, device=device)
    gathered = [torch.empty_like(local) for _ in range(16)]
    dist.all_gather(gathered, local, group=group)
    rows = [tuple(row.cpu().tolist()) for row in gathered]
    if any(row[0] for row in rows) or any(row != rows[0] for row in rows):
        raise RuntimeError('WORLD16 QSA mode or geometry rejected')
    return observed


def agree_world16(observed, *, group, device):
    return _agree_world16(observed, group=group, device=device, allow_aprime=False)


def agree_model_state_world16(observed, *, group, device):
    """Synchronize live model settings for 2K A-prime or 3K B."""
    return _agree_world16(observed, group=group, device=device, allow_aprime=True)


def check_staged_batches(batches, *, accumulation=2):
    """Check GA2 or GA4 actual 3072-position CPU packs, including padding.

    Returns only loss counts. These counts validate the structure, not sample
    identity, real offset tensors, optimizer semantics, or numerical equality.
    """
    if type(accumulation) is not int or accumulation not in (2,4) or type(batches) not in (tuple, list) or len(batches) != accumulation:
        raise ValueError('3K requires the configured staged batches')
    result = []
    for batch in batches:
        if batch.input_ids.shape != (1, 3072):
            raise ValueError('expected one fixed 3072-position pack')
        segments = batch.segment_lengths
        if not isinstance(segments, (tuple, list)) or not segments:
            raise ValueError('explicit physical segments required')
        if any(type(length) is not int or length <= 0 or length // 4 > 512
               for length in segments):
            raise ValueError('physical QSA segment exceeds 2051 positions or is invalid')
        if (batch.pixel_values.numel() == 0 or batch.image_grid_thw.numel() == 0
                or batch.image_grid_thw.ndim != 2 or batch.image_grid_thw.shape[1] != 3
                or not bool((batch.image_grid_thw > 0).all())):
            raise ValueError('3K pack requires valid visual inputs')
        result.append(batch_loss_counts(batch, trunk_qsa_layers=12, block_size=4))
    return tuple(result)


def agree_staged_batches(batches, *, group, device, accumulation=2):
    """Collectively reject any rank's invalid GA2 before model forward.

    Every rank must call in the same order after staging and before any rank
    consumes a batch. On failure the caller must abort its no-save session.
    """
    if not dist.is_initialized() or dist.get_world_size() != 16 or group is not dist.group.WORLD:
        raise ValueError('requires initialized canonical WORLD16 group')
    device = torch.device(device)
    backend = dist.get_backend(group)
    if backend == 'gloo':
        if device.type != 'cpu' or device.index is not None:
            raise ValueError('Gloo agreement requires CPU')
    elif backend == 'nccl':
        if (device.type != 'cuda' or device.index is None or not torch.cuda.is_available()
                or device.index != torch.cuda.current_device()):
            raise ValueError('NCCL agreement requires current CUDA device')
    else:
        raise ValueError('unsupported WORLD backend')
    try:
        counts, failed = check_staged_batches(batches, accumulation=accumulation), 0
    except Exception:
        counts, failed = None, 1
    vote = torch.tensor([failed], dtype=torch.int64, device=device)
    dist.all_reduce(vote, op=dist.ReduceOp.SUM, group=group)
    if int(vote.item()):
        raise RuntimeError('WORLD16 staged 3K QSA geometry rejected')
    return counts


def preflight_no_save_update(session, observed, *, device):
    """Gate a staged research B update before returning batches to the model.

    All WORLD ranks must call unconditionally, including default-off arms.
    Caller supplies live observed settings; this is not an identity proof.
    A rejection poisons the no-save session and must not be retried.
    """
    group = dist.group.WORLD
    try:
        agree_world16(observed, group=group, device=device)
        try:
            buffer, loader = session.buffer, session.loader
            ready = (not session._closed and session.dp_group is group
                     and buffer.loader is loader and buffer.global_counts is not None
                     and buffer.cursor == 0 and buffer.accumulation in (2,4)
                     and loader.grad_accumulation == buffer.accumulation == observed.accumulation
                     and loader.dp_size == 16 and loader.dp_rank == dist.get_rank()
                     and loader.variant == 'B' and loader.physical == 3072)
            if not ready:
                raise ValueError('no-save 3K B session is not ready')
            batches = buffer.batches
        except Exception:
            batches = None
        return agree_staged_batches(batches, group=group, device=device, accumulation=observed.accumulation)
    except Exception:
        session.abort()
        raise
