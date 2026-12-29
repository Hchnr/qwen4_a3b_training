"""Slow, document-local QSA distillation oracle for small CPU test cases.

Inputs to ``document_kl`` have already had the model's projection, Q/K norm,
and rotary position embedding applied. In particular, indexer keys must first
be mean-pooled by block and then normalized and rotated at the block start.
The reference intentionally avoids importing the model's selection implementation.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class QueryResult:
    position: int
    candidates: int
    selected: tuple[int, ...]
    teacher: torch.Tensor
    loss: torch.Tensor


def pool_raw_keys(raw_keys, block_size=4):
    """Pool complete blocks, preserving float64 for finite-difference tests."""
    if raw_keys.ndim != 2 or block_size < 1:
        raise ValueError("raw keys must have shape [length, dimension]")
    count = raw_keys.shape[0] // block_size
    accumulation = torch.float64 if raw_keys.dtype == torch.float64 else torch.float32
    return raw_keys[: count * block_size].reshape(count, block_size, raw_keys.shape[1]).to(accumulation).mean(1).to(raw_keys.dtype)


def query_counts(length, *, block_size=4, budget_blocks=512, mtp=False):
    if length < 0 or block_size < 1 or budget_blocks < 1:
        raise ValueError("invalid length or budget")
    stop = max(0, length - int(mtp))
    candidates = [(p + 1) // block_size for p in range(stop)]
    return sum(n > 0 for n in candidates), sum(n > budget_blocks for n in candidates)


def document_kl(index_q, index_keys, teacher_q, teacher_k, *, block_size=4, budget_blocks=512,
                mtp=False, attention_scale=None):
    """Return summed KL and per-query evidence for one unpadded document.

    index_q is [length, index_heads, index_dim], index_keys is
    [floor(length/block_size), index_dim], teacher_q is [length, q_heads,
    head_dim] and teacher_k is [length, kv_heads, head_dim]. Teacher inputs
    are detached inside this function. A stable tie chooses the lower block ID.
    Tail tokens participate only in the teacher softmax, not in the block target.
    """
    if index_q.ndim != 3 or index_keys.ndim != 2 or teacher_q.ndim != 3 or teacher_k.ndim != 3:
        raise ValueError("invalid input ranks")
    length, _, dimension = index_q.shape
    if (block_size < 1 or budget_blocks < 1 or dimension < 1
            or index_keys.shape != (length // block_size, dimension)
            or teacher_q.shape[0] != length or teacher_k.shape[0] != length
            or teacher_q.shape[-1] != teacher_k.shape[-1]
            or teacher_k.shape[1] < 1 or teacher_q.shape[1] % teacher_k.shape[1]):
        raise ValueError("incompatible shapes or budget")
    if any(x.device != index_q.device for x in (index_keys, teacher_q, teacher_k)):
        raise ValueError("all inputs must share a device")
    teacher_q, teacher_k = teacher_q.detach(), teacher_k.detach()
    scale = attention_scale if attention_scale is not None else teacher_q.shape[-1] ** -0.5
    dtype = torch.float64 if index_q.dtype == torch.float64 else torch.float32
    total = (index_q.sum() + index_keys.sum()) * 0
    rows = []
    for pos in range(max(0, length - int(mtp))):
        candidates = (pos + 1) // block_size
        if not candidates:
            continue
        scores = torch.relu(index_q[pos].to(dtype) @ index_keys[:candidates].to(dtype).T).sum(0)
        scores = scores / math.sqrt(dimension)
        # Python sorting is deliberate: selection and tie behavior are independent
        # from torch.topk and do not acquire a gradient.
        values = scores.detach().cpu().tolist()
        chosen = sorted(range(candidates), key=lambda i: (-values[i], i))[:budget_blocks]
        selected = tuple(sorted(chosen))
        tokens = [block * block_size + offset for block in selected for offset in range(block_size)]
        tokens.extend(range(candidates * block_size, pos + 1))
        # GQA maps consecutive groups of query heads to each KV head.
        q = teacher_q[pos].to(dtype)
        k = teacher_k[tokens].to(dtype).repeat_interleave(q.shape[0] // teacher_k.shape[1], dim=1)
        logits = torch.einsum("hd,thd->ht", q, k) * scale
        token_probs = torch.softmax(logits, dim=-1).mean(0)
        pooled = token_probs[:len(selected) * block_size].reshape(len(selected), block_size).max(dim=1).values
        teacher = pooled / pooled.sum()
        log_student = torch.log_softmax(scores[list(selected)], dim=0)
        positive = teacher > 0
        loss = (teacher[positive] * (teacher[positive].log() - log_student[positive])).sum()
        total = total + loss
        rows.append(QueryResult(pos, candidates, selected, teacher, loss))
    return total, rows
