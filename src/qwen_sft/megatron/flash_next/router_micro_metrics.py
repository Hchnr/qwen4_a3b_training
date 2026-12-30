"""Optional, sample-free per-microbatch router observation for Flash-Next.

This diagnostic only observes router outputs. It does not prove dispatch or
measure CUDA time. Device reductions have real, as-yet-unmeasured overhead.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path

import torch


def enabled_from_environment(env):
    value = env.get('QWEN_FLASH_ROUTER_MICRO_METRICS', '0')
    if value not in ('0', '1'):
        raise ValueError('QWEN_FLASH_ROUTER_MICRO_METRICS must be 0 or 1')
    return value == '1'


@dataclass(frozen=True)
class Observation:
    layer: str
    slot: int
    physical_tokens: int
    nonpadding_tokens: int
    num_experts: int
    topk: int
    physical_counts: torch.Tensor
    nonpadding_counts: torch.Tensor
    mtp_eligible_counts: torch.Tensor
    mtp_eligible_tokens: torch.Tensor
    invalid_token_rows: torch.Tensor


@torch.no_grad()
def capture(*, layer, slot, routing_map, experts, topk, nonpadding_tokens,
            mtp_eligible_mask, physical_counts):
    """Accumulate fixed-shape device tensors; never copy a per-token map to host."""
    if (not isinstance(layer, str) or type(slot) is not int or slot < 0
            or type(experts) is not int or type(topk) is not int
            or experts < 1 or not 1 <= topk <= experts
            or not isinstance(routing_map, torch.Tensor) or routing_map.ndim != 2):
        raise ValueError('invalid router observation metadata')
    physical = routing_map.shape[0]
    if (type(nonpadding_tokens) is not int or not 0 <= nonpadding_tokens <= physical
            or not isinstance(mtp_eligible_mask, torch.Tensor)
            or mtp_eligible_mask.shape != (physical,) or mtp_eligible_mask.dtype != torch.bool
            or mtp_eligible_mask.device != routing_map.device
            or not isinstance(physical_counts, torch.Tensor)
            or physical_counts.shape != (experts,) or physical_counts.dtype != torch.int64
            or physical_counts.device != routing_map.device):
        raise ValueError('invalid staged-batch router geometry')
    nonpadding_mask = torch.arange(physical, device=routing_map.device) < nonpadding_tokens
    if routing_map.dtype == torch.bool and routing_map.shape[1] == experts:
        nonpadding = torch.where(nonpadding_mask[:, None], routing_map, False).sum(dim=0, dtype=torch.int64)
        eligible = (torch.where(mtp_eligible_mask[:, None], routing_map, False).sum(dim=0, dtype=torch.int64)
                    if layer == 'mtp.0' else nonpadding)
        invalid_rows = routing_map.sum(dim=1, dtype=torch.int64).ne(topk)
    elif routing_map.dtype in (torch.int32, torch.int64) and routing_map.shape[1] == topk:
        ids = routing_map.to(dtype=torch.int64)
        valid = (ids >= 0) & (ids < experts)
        safe = ids.clamp(0, experts - 1).reshape(-1)
        nonpadding = torch.zeros(experts, device=ids.device, dtype=torch.int64)
        nonpadding.scatter_add_(0, safe, (valid & nonpadding_mask[:, None]).reshape(-1).to(torch.int64))
        if layer == 'mtp.0':
            eligible = torch.zeros_like(nonpadding)
            eligible.scatter_add_(0, safe, (valid & mtp_eligible_mask[:, None]).reshape(-1).to(torch.int64))
        else:
            eligible = nonpadding
        sorted_ids = ids.sort(dim=1).values
        invalid_rows = (~valid).any(dim=1) | (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any(dim=1)
    else:
        raise ValueError('unsupported router representation')
    return Observation(layer, slot, physical, nonpadding_tokens, experts, topk, physical_counts.detach(),
                       nonpadding, eligible, mtp_eligible_mask.sum(dtype=torch.int64),
                       invalid_rows.sum(dtype=torch.int64))


def build_record(*, iteration, rank, observations, expected_layers, microbatches, world_rank=None):
    """Materialize once at step end, rejecting missing/repeated layer/slot entries."""
    if type(iteration) is not int or iteration <= 0 or type(rank) is not int or rank < 0:
        raise ValueError('invalid iteration or rank')
    if world_rank is not None and (type(world_rank) is not int or world_rank < 0):
        raise ValueError('invalid WORLD rank')
    expected = [(layer, slot) for layer in expected_layers for slot in range(microbatches)]
    actual = [(item.layer, item.slot) for item in observations]
    if not expected or actual != expected:
        raise ValueError('router observation coverage or order differs from expected layers and slots')
    vectors = torch.stack([torch.stack((x.physical_counts, x.nonpadding_counts, x.mtp_eligible_counts))
                           for x in observations]).cpu().tolist()
    scalars = torch.stack([torch.stack((x.mtp_eligible_tokens, x.invalid_token_rows))
                           for x in observations]).cpu().tolist()
    rows = []
    for obs, (physical, nonpadding, eligible), (eligible_tokens, invalid_rows) in zip(
            observations, vectors, scalars, strict=True):
        rows.append({'layer': obs.layer, 'microbatch': obs.slot,
                     'num_experts': obs.num_experts, 'topk': obs.topk,
                     'physical_tokens': obs.physical_tokens,
                     'nonpadding_tokens': obs.nonpadding_tokens,
                     'mtp_eligible_tokens': eligible_tokens,
                     'physical_expert_counts': physical,
                     'nonpadding_expert_counts': nonpadding,
                     'mtp_eligible_expert_counts': eligible,
                     'invalid_token_rows': invalid_rows})
    return {'schema': 'flash_next_router_micro_metrics_v1', 'iteration': iteration,
            'dp_rank': rank, 'world_rank': world_rank, 'microbatches': microbatches,
            'semantics': 'router output only; not dispatcher execution or device timing', 'observations': rows}


def append_private(path, record):
    """Append aggregate counts only, with 0600 permissions and no symlinks."""
    path = Path(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC | os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        if os.fstat(fd).st_mode & 0o077:
            raise PermissionError('micro router metrics file must not be group/world accessible')
        data = (json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n').encode()
        with os.fdopen(fd, 'ab', closefd=False) as stream:
            stream.write(data)
            stream.flush()
    finally:
        os.close(fd)
