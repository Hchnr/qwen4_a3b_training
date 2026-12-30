"""Isolated genuine Top-10 capture/replay helpers; never wired into training.

The caller supplies pinned Megatron RouterReplay and RouterReplayAction. A
fixture contains synthetic router scores/indices only and is not a checkpoint.
Replay keeps the current scores' autograd graph, and can optionally require the
exact captured input scores for a fixed-input local expert semantic contract.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json

import torch


@dataclass(frozen=True)
class LogicalRouteFixture:
    shape: tuple[int, int]
    score_dtype: str
    k: int
    indices: torch.Tensor
    selected_scores: torch.Tensor
    scores_sha256: str
    sha256: str


def _tensor_bytes(value):
    return value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()


def _score_hash(scores):
    meta = json.dumps({'shape': list(scores.shape), 'dtype': str(scores.dtype)},
                      sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(meta + b'\0' + _tensor_bytes(scores)).hexdigest()


def _fixture_hash(shape, dtype, k, indices, selected_scores, scores_sha256):
    meta = json.dumps({'shape': list(shape), 'score_dtype': dtype, 'k': k, 'scores_sha256': scores_sha256},
                      sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(meta + b'\0' + _tensor_bytes(indices) + b'\0' + _tensor_bytes(selected_scores)).hexdigest()


def _validate_scores(scores, k):
    if (not isinstance(scores, torch.Tensor) or scores.ndim != 2 or not scores.is_floating_point()
            or type(k) is not int or k != 10 or scores.shape[0] < 1 or scores.shape[1] < k
            or not bool(torch.isfinite(scores).all().item())):
        raise ValueError('finite two-dimensional genuine Top-10 scores required')


def _validate_indices(indices, rows, experts, k):
    if (not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64
            or tuple(indices.shape) != (rows, k)):
        raise ValueError('ordered Top-10 indices have wrong shape or dtype')
    if bool(((indices < 0) | (indices >= experts)).any().item()):
        raise ValueError('ordered Top-10 index outside expert range')
    if bool((torch.sort(indices, dim=1).values[:, 1:] == torch.sort(indices, dim=1).values[:, :-1]).any().item()):
        raise ValueError('ordered Top-10 contains duplicate expert')


@contextmanager
def _isolated_replay(replay_class):
    registry = getattr(replay_class, 'global_router_replay_instances', None)
    if not isinstance(registry, list):
        raise ValueError('pinned RouterReplay registry unavailable')
    instance = replay_class()
    if sum(entry is instance for entry in registry) != 1:
        registry[:] = [entry for entry in registry if entry is not instance]
        raise ValueError('RouterReplay registration mismatch')
    try:
        yield instance
    finally:
        # Do not clear or alter any other router's global state.
        for i, entry in enumerate(registry):
            if entry is instance:
                registry.pop(i)
                break


def capture_real_topk(scores, *, k=10, compute_topk, replay_class, action_enum):
    _validate_scores(scores, k)
    with _isolated_replay(replay_class) as replay:
        replay.set_router_replay_action(action_enum.RECORD)
        selected, indices = replay.get_replay_topk(scores, k, default_compute_topk=compute_topk)
        recorded = replay.get_recorded_indices()
        _validate_indices(indices, *scores.shape, k)
        if not isinstance(recorded, torch.Tensor) or not torch.equal(recorded, indices):
            raise ValueError('pinned RouterReplay did not record the returned order')
        if (not isinstance(selected, torch.Tensor) or selected.dtype != scores.dtype
                or selected.shape != indices.shape or not bool(torch.isfinite(selected).all().item())
                or not torch.equal(selected.detach(), scores.detach().gather(1, indices))):
            raise ValueError('selected scores do not match captured indices')
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter(1, indices, True)
        outside = scores.detach().masked_fill(mask, -torch.inf).amax(dim=1)
        if bool((selected.detach().amin(dim=1) < outside).any().item()):
            raise ValueError('captured expert set is not genuine Top-10')
        index_copy = indices.detach().to(device='cpu', dtype=torch.int64).contiguous().clone()
        score_copy = selected.detach().to(device='cpu').contiguous().clone()
        shape, dtype, scores_digest = tuple(scores.shape), str(scores.dtype), _score_hash(scores)
        fingerprint = _fixture_hash(shape, dtype, k, index_copy, score_copy, scores_digest)
        fixture = LogicalRouteFixture(shape, dtype, k, index_copy, score_copy, scores_digest, fingerprint)
        return selected, fixture


def replay_topk(scores, fixture, *, replay_class, action_enum, require_anchor_scores=False):
    if not isinstance(fixture, LogicalRouteFixture):
        raise ValueError('logical route fixture required')
    _validate_scores(scores, fixture.k)
    if tuple(scores.shape) != fixture.shape or str(scores.dtype) != fixture.score_dtype:
        raise ValueError('fixture scores shape or dtype differs')
    _validate_indices(fixture.indices, *fixture.shape, fixture.k)
    if (fixture.indices.device.type != 'cpu' or fixture.selected_scores.device.type != 'cpu'
            or fixture.selected_scores.shape != fixture.indices.shape
            or str(fixture.selected_scores.dtype) != fixture.score_dtype
            or not bool(torch.isfinite(fixture.selected_scores).all().item())
            or _fixture_hash(fixture.shape, fixture.score_dtype, fixture.k, fixture.indices,
                             fixture.selected_scores, fixture.scores_sha256) != fixture.sha256):
        raise ValueError('fixture is malformed or altered')
    if require_anchor_scores and _score_hash(scores) != fixture.scores_sha256:
        raise ValueError('fixed-input contract requires exact anchor scores')
    indices = fixture.indices.to(device=scores.device)
    with _isolated_replay(replay_class) as replay:
        replay.set_target_indices(indices)
        replay.set_router_replay_action(action_enum.REPLAY_FORWARD)
        selected, actual = replay.get_replay_topk(scores, fixture.k)
        if (not isinstance(actual, torch.Tensor) or not torch.equal(actual, indices)
                or not isinstance(selected, torch.Tensor) or selected.shape != indices.shape
                or not torch.equal(selected.detach(), scores.detach().gather(1, indices))):
            raise ValueError('pinned RouterReplay returned unexpected indices or scores')
        return selected, actual
