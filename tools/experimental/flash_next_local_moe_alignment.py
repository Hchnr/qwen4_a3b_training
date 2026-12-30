"""Diagnostic token identity and alignment for a no-save single-MoE contract.

The first two synthetic activation channels carry source rank and token index.
They are ordinary model inputs and survive the native all-to-all permutation;
this is an intrusive correctness fixture, never a performance workload.
"""
import torch

EXPERTS = 16
TOPK = 10
LOCAL_EXPERTS = 8


def _mapping(physical_to_logical):
    mapping = tuple(physical_to_logical)
    if len(mapping) != EXPERTS or any(type(value) is not int for value in mapping) or set(mapping) != set(range(EXPERTS)):
        raise ValueError('physical-to-logical expert mapping must be a permutation')
    return mapping


def _sources(source_ranks):
    ranks = tuple(source_ranks)
    if len(ranks) != 2 or any(type(rank) is not int for rank in ranks):
        raise ValueError('sources must be one declared two-rank EP group')
    ranks = tuple(sorted(ranks))
    if ranks not in ((0, 1), (2, 3)):
        raise ValueError('sources must be one declared two-rank EP group')
    return ranks


def tag_tokens(x, source_rank):
    if (type(source_rank) is not int or not 0 <= source_rank < 4
            or not isinstance(x, torch.Tensor) or x.ndim != 2
            or x.dtype not in (torch.bfloat16, torch.float32)
            or not 1 <= x.shape[0] <= 128 or x.shape[1] < 3
            or not bool(torch.isfinite(x).all().item())):
        raise ValueError('finite BF16/FP32 synthetic token matrix and rank required')
    result = x.contiguous().clone()
    result[:, 0] = source_rank
    result[:, 1] = torch.arange(x.shape[0], device=x.device, dtype=x.dtype)
    return result


def expected_assignments(routes_by_rank, physical_to_logical, ep_rank):
    mapping = _mapping(physical_to_logical)
    if type(ep_rank) is not int or ep_rank not in (0, 1) or not isinstance(routes_by_rank, dict):
        raise ValueError('invalid EP owner or routing dictionary')
    _sources(routes_by_rank)
    logical_to_physical = {logical: physical for physical, logical in enumerate(mapping)}
    expected = set()
    for source, indices in routes_by_rank.items():
        if (not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64
                or indices.ndim != 2 or indices.shape[1] != TOPK or not 1 <= indices.shape[0] <= 128):
            raise ValueError('ordered true Top-10 routes required')
        rows = indices.detach().cpu().tolist()
        for token, ids in enumerate(rows):
            if len(set(ids)) != TOPK or any(not 0 <= logical < EXPERTS for logical in ids):
                raise ValueError('invalid or duplicate logical expert in route')
            for logical in ids:
                if logical_to_physical[logical] // LOCAL_EXPERTS == ep_rank:
                    expected.add((logical, source, token))
    return frozenset(expected)


def align_expert_batches(dispatched_input, tokens_per_expert, expert_values, physical_to_logical,
                         ep_rank, source_ranks, originals):
    mapping = _mapping(physical_to_logical)
    ranks = _sources(source_ranks)
    if type(ep_rank) is not int or ep_rank not in (0, 1) or not isinstance(originals, dict) or set(originals) != set(ranks):
        raise ValueError('invalid owner or original token coverage')
    if (not isinstance(dispatched_input, torch.Tensor) or dispatched_input.ndim != 2
            or not isinstance(expert_values, torch.Tensor) or expert_values.ndim != 2
            or expert_values.shape != dispatched_input.shape or expert_values.dtype != dispatched_input.dtype
            or dispatched_input.shape[1] < 3
            or not bool(torch.isfinite(dispatched_input).all().item())
            or not bool(torch.isfinite(expert_values).all().item())):
        raise ValueError('invalid dispatched input or expert values')
    counts = tokens_per_expert.detach().cpu().tolist() if isinstance(tokens_per_expert, torch.Tensor) else list(tokens_per_expert)
    if len(counts) != LOCAL_EXPERTS or any(type(count) is not int or count < 0 for count in counts) or sum(counts) != dispatched_input.shape[0]:
        raise ValueError('invalid per-expert token counts')
    inputs = dispatched_input.detach().cpu()
    values = expert_values.detach().cpu()
    references = {}
    for rank in ranks:
        original = originals[rank]
        if (not isinstance(original, torch.Tensor) or original.ndim != 2
                or original.shape[1] != inputs.shape[1] or original.dtype != inputs.dtype
                or not 1 <= original.shape[0] <= 128 or not bool(torch.isfinite(original).all().item())):
            raise ValueError('invalid original token matrix')
        original = original.detach().cpu()
        if not torch.equal(original[:, 0], torch.full_like(original[:, 0], rank)) or not torch.equal(
                original[:, 1], torch.arange(original.shape[0], dtype=original.dtype)):
            raise ValueError('original rank/token tags invalid')
        references[rank] = original
    aligned, offset = {}, 0
    for slot, count in enumerate(counts):
        logical = mapping[ep_rank * LOCAL_EXPERTS + slot]
        for row in range(offset, offset + count):
            source_float, token_float = float(inputs[row, 0]), float(inputs[row, 1])
            source, token = int(source_float), int(token_float)
            if (source_float != source or token_float != token or source not in references
                    or not 0 <= token < references[source].shape[0]):
                raise ValueError('invalid dispatched source/token tag')
            if not torch.equal(inputs[row], references[source][token]):
                raise ValueError('dispatched input differs from original token')
            key = (logical, source, token)
            if key in aligned:
                raise ValueError('duplicate logical expert/source/token assignment')
            aligned[key] = (inputs[row].clone(), values[row].clone())
        offset += count
    return aligned


def require_complete_assignments(aligned, expected):
    if not isinstance(aligned, dict) or not isinstance(expected, (set, frozenset)) or set(aligned) != set(expected):
        raise ValueError('missing or unexpected expert/source/token assignments')


class SingleMoEProbe(torch.nn.Module):
    """Caller must invoke this module through the real MFSDP root wrapper."""
    def __init__(self, moe):
        super().__init__()
        self.moe = moe

    def forward(self, hidden_states, *, replay_topk_idx=None):
        output = self.moe(hidden_states, replay_topk_idx=replay_topk_idx)
        if not isinstance(output, tuple) or len(output) != 2 or output[1] is not None:
            raise RuntimeError('unexpected MoE output or bias')
        return output[0]
