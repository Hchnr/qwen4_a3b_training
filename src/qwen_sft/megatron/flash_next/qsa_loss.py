"""Chunked QSA indexer distillation on already projected and rotated tensors.

This helper is not yet wired into model forward or activation recomputation.
The caller must pool index keys before K normalization and RoPE, provide each
segment's rotated pooled keys, and preserve the original multimodal positions.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class QSAKLLoss:
    loss_sum: torch.Tensor
    valid_queries: int
    pruned_queries: int
    # Each entry is (segment index, local query position, sorted block IDs).
    # Diagnostics synchronize to CPU and should stay disabled in training.
    selections: tuple[tuple[int, int, tuple[int, ...]], ...] = ()


def pool_raw_keys(raw_keys: torch.Tensor, block_size: int = 4) -> torch.Tensor:
    """Mean complete contiguous raw-key blocks in FP32 (FP64 for testing)."""
    if raw_keys.ndim != 2 or block_size < 1:
        raise ValueError("expected [length, dimension] keys and positive block size")
    count, dim = raw_keys.shape[0] // block_size, raw_keys.shape[1]
    dtype = torch.float64 if raw_keys.dtype == torch.float64 else torch.float32
    return raw_keys[:count * block_size].reshape(count, block_size, dim).to(dtype).mean(1).to(raw_keys.dtype)


def qsa_kl_loss(index_q: torch.Tensor, index_keys: list[torch.Tensor], teacher_q: torch.Tensor,
                teacher_k: torch.Tensor, segment_lengths: list[int] | tuple[int, ...], *,
                valid_lengths: list[int] | tuple[int, ...] | None = None, block_size: int = 4,
                budget_blocks: int = 512, query_chunk: int = 64, mtp: bool = False,
                attention_scale: float | None = None, record_selections: bool = False,
                selected_block_ids: list[torch.Tensor] | None = None, dense_implicit: bool = False,
                precast_teacher: bool = False) -> QSAKLLoss:
    """Compute the unnormalized KL over true queries in packed documents.

    ``index_q`` is [T,index_heads,index_dim] and ``index_keys`` contains one
    [floor(valid_length/block_size),index_dim] tensor per segment. Teacher Q/K
    are [T,q_heads,head_dim] and [T,kv_heads,head_dim]. Segments occupy
    ``segment_lengths`` physical slots, and ``valid_lengths`` specifies their
    non-padding prefixes. Each document is processed independently. MTP omits
    its final real position, which has no next input in the same document.

    For actual training pass ``selected_block_ids`` from the main attention, one
    integer tensor per segment of shape [real_length, min(budget, real//block)]
    with -1 for unused slots. Each query must list exactly the visible selection
    count, with no duplicates or out-of-causal-range IDs. The fallback stable
    sorting path is for independent testing and its tie rule differs from the
    pinned attention topk.

    The output sum remains differentiable through index Q and K. Teacher inputs
    and discrete IDs are detached. Query chunking bounds temporary attention
    tensors, but ordinary autograd retains its student graph until backward.
    ``precast_teacher`` optionally retains FP32 (or FP64 in tests) copies of the
    detached full teacher Q/K for this call, trading memory for fewer repeated
    casts. The tensors are never cached across calls or optimizer updates.
    """
    if any(x.ndim != 3 for x in (index_q, teacher_q, teacher_k)):
        raise ValueError("Q and teacher tensors must have rank three")
    lengths = tuple(segment_lengths)
    valid = tuple(valid_lengths) if valid_lengths is not None else lengths
    if (not lengths or len(lengths) != len(valid) or len(lengths) != len(index_keys)
            or any(type(n) is not int or n < 0 for n in lengths + valid)
            or any(v > n for v, n in zip(valid, lengths))
            or sum(lengths) != index_q.shape[0]
            or teacher_q.shape[0] != index_q.shape[0] or teacher_k.shape[0] != index_q.shape[0]):
        raise ValueError("invalid packed segment lengths")
    if (type(block_size) is not int or block_size < 1 or type(budget_blocks) is not int or budget_blocks < 1
            or type(query_chunk) is not int or query_chunk < 1):
        raise ValueError("block size, budget and chunk size must be positive integers")
    _, index_heads, index_dim = index_q.shape
    _, heads, dim = teacher_q.shape
    kv_heads = teacher_k.shape[1]
    if (not index_heads or not index_dim or not heads or not dim or not kv_heads
            or heads % kv_heads or teacher_k.shape[2] != dim
            or any(k.ndim != 2 or k.shape != (v // block_size, index_dim)
                   for k, v in zip(index_keys, valid))):
        raise ValueError("incompatible Q/K geometry")
    if any(x.device != index_q.device for x in (teacher_q, teacher_k, *index_keys)):
        raise ValueError("Q/K tensors must be on the same device")
    if any(not x.is_floating_point() for x in (index_q, teacher_q, teacher_k, *index_keys)):
        raise ValueError("Q/K tensors must use floating-point dtype")
    if attention_scale is not None and (not math.isfinite(attention_scale) or attention_scale <= 0):
        raise ValueError("attention scale must be positive and finite")
    if type(dense_implicit) is not bool:
        raise ValueError("dense_implicit must be bool")
    if type(precast_teacher) is not bool:
        raise ValueError("precast_teacher must be bool")
    if dense_implicit and (selected_block_ids is not None or record_selections
                           or any(real // block_size > budget_blocks for real in valid)):
        raise ValueError("implicit dense selection requires all real blocks within budget")
    if selected_block_ids is not None:
        if len(selected_block_ids) != len(lengths):
            raise ValueError("one selected block tensor is required per segment")
        for real, ids in zip(valid, selected_block_ids):
            width = min(budget_blocks, real // block_size)
            if (ids.ndim != 2 or ids.shape != (real, width) or ids.device != index_q.device
                    or ids.dtype not in (torch.int32, torch.int64)):
                raise ValueError("invalid selected block tensor shape, device or dtype")
            end = max(0, real - int(mtp))
            active = ids[:end]
            candidates = (torch.arange(end, device=index_q.device) + 1) // block_size
            present = active >= 0
            invalid = ((active < -1) | (present & (active >= candidates[:, None]))).any()
            wrong_count = (present.sum(1) != candidates.clamp(max=budget_blocks)).any()
            # Consecutive nonnegative entries after sorting detect duplicates.
            ordered = active.sort(dim=1).values
            duplicates = ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
            if bool((invalid | wrong_count | duplicates).item()):
                raise ValueError("invalid selected block IDs or causal coverage")
    scale = attention_scale if attention_scale is not None else dim ** -0.5
    dtype = torch.float64 if index_q.dtype == torch.float64 else torch.float32
    total = index_q.sum() * 0
    for key in index_keys:
        total = total + key.sum() * 0
    selections = []
    valid_queries = pruned_queries = offset = 0
    tq, tk = teacher_q.detach(), teacher_k.detach()
    teacher_prepared = False
    device = index_q.device
    for doc, (physical, real, keys) in enumerate(zip(lengths, valid, index_keys)):
        end = max(0, real - int(mtp))
        valid_queries += max(0, end - block_size + 1)
        pruned_queries += max(0, end - (budget_blocks + 1) * block_size + 1)
        for start in range(block_size - 1, end, query_chunk):
            stop = min(end, start + query_chunk)
            positions = torch.arange(start, stop, device=device)
            candidates = (positions + 1) // block_size
            max_candidates = stop // block_size
            n_select = min(budget_blocks, max_candidates)
            scores = torch.einsum("chd,bd->chb", index_q[offset + start:offset + stop].to(dtype),
                                  keys[:max_candidates].to(dtype))
            scores = scores.relu().sum(1) / math.sqrt(index_dim)
            block_ids = torch.arange(max_candidates, device=device)
            candidate_mask = block_ids.unsqueeze(0) < candidates.unsqueeze(1)
            if dense_implicit:
                # Shape-only dense sentinel: every causally visible block is selected.
                selected = torch.arange(n_select, device=device).expand(stop - start, -1)
                selected_valid = selected < candidates.unsqueeze(1)
            elif selected_block_ids is None:
                masked_scores = scores.detach().masked_fill(~candidate_mask, -torch.inf)
                # Stable ties pick lower block IDs in the testing fallback.
                selected = torch.argsort(masked_scores, dim=1, descending=True, stable=True)[:, :n_select]
                selected = selected.sort(dim=1).values
                selected_valid = selected < candidates.unsqueeze(1)
            else:
                # Sort physical IDs and move -1 padding to the end before gather.
                supplied = selected_block_ids[doc][start:stop].detach().long()
                selected = supplied.masked_fill(supplied < 0, max_candidates).sort(dim=1).values[:, :n_select]
                selected_valid = selected < max_candidates
                selected = selected.clamp(max=max_candidates - 1)
            student = scores.gather(1, selected).masked_fill(~selected_valid, -torch.inf)
            with torch.no_grad():
                # Teacher tensors are detached and never modified. Casting once before
                # repeated indexing is value-equivalent to casting each gathered
                # slice, while keeping the original path available for A/B runs.
                # Delay allocation until a nonempty chunk actually needs a teacher.
                if precast_teacher and not teacher_prepared:
                    tq, tk = tq.to(dtype), tk.to(dtype)
                    teacher_prepared = True
                block_offsets = torch.arange(block_size, device=device)
                tokens = (selected.unsqueeze(-1) * block_size + block_offsets).reshape(stop - start, -1)
                block_mask = selected_valid.unsqueeze(-1).expand(-1, -1, block_size).reshape(stop - start, -1)
                tail_offsets = torch.arange(block_size - 1, device=device)
                tail = candidates.unsqueeze(1) * block_size + tail_offsets
                tail_mask = tail <= positions.unsqueeze(1)
                token_ids = torch.cat((tokens, tail), dim=1).clamp(max=max(real - 1, 0))
                token_mask = torch.cat((block_mask, tail_mask), dim=1)
                q = tq[offset + start:offset + stop].to(dtype).reshape(stop - start, kv_heads, heads // kv_heads, dim)
                k = tk[offset + token_ids].to(dtype)
                logits = torch.einsum("cghd,ctgd->cght", q, k).reshape(stop - start, heads, -1) * scale
                logits = logits.masked_fill(~token_mask.unsqueeze(1), -torch.inf)
                probabilities = logits.softmax(-1).mean(1)
                pooled = probabilities[:, :n_select * block_size].reshape(stop - start, n_select, block_size).amax(-1)
                target = pooled / pooled.sum(-1, keepdim=True)
            log_student = torch.log_softmax(student, dim=-1).masked_fill(~selected_valid, 0)
            # Clamp only before log, with the target multiplier preserving exact zero.
            kl = target * (target.clamp_min(torch.finfo(dtype).tiny).log() - log_student)
            total = total + kl.sum()
            if record_selections:
                for pos, ids, keep in zip(positions.tolist(), selected.tolist(), selected_valid.tolist()):
                    selections.append((doc, pos, tuple(i for i, is_valid in zip(ids, keep) if is_valid)))
        offset += physical
    return QSAKLLoss(total, valid_queries, pruned_queries, tuple(selections))
