"""Full-row Action58 cross entropy over the output weight's native FSDP2 shards."""

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

from .chunked_head import _project


def _gather_sources(local, group):
    gathered = local.new_empty((group.size() * local.size(0), *local.shape[1:]))
    dist.all_gather_into_tensor(gathered, local.contiguous(), group=group)
    return gathered.view(group.size(), *local.shape)


def _loss_and_derivative(logits, labels, mask, group, need_grad):
    if logits.is_cuda:
        from transformer_engine.pytorch.triton.cross_entropy import cross_entropy_backward, cross_entropy_forward

        loss, saved, stats, target, count, rank, world, _ = cross_entropy_forward(
            logits.unsqueeze(0), labels.unsqueeze(0), label_smoothing=0., reduce_loss=False,
            dist_process_group=group, ignore_idx=-100, overwrite_input=True,
        )
        delta = None
        if need_grad:
            delta = cross_entropy_backward(
                saved, stats, target, count, mask, label_smoothing=0., reduce_loss=False,
                rank=rank, world_size=world, ignore_idx=-100,
            ).view_as(logits)
        return loss.flatten(), delta

    scores = logits.float()
    width = logits.size(1)
    local = labels - group.rank() * width
    own = (local >= 0) & (local < width)
    index = local.clamp(0, width - 1)[:, None]
    maximum = scores.amax(dim=1)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
    exponentials = (scores - maximum[:, None]).exp()
    target = scores.gather(1, index).flatten().masked_fill(~own, 0)
    stats = torch.stack((exponentials.sum(dim=1), target))
    dist.all_reduce(stats, group=group)
    denominator, target = stats.unbind()
    active = labels != -100
    loss = (maximum + denominator.log() - target).masked_fill(~active, 0)
    if not need_grad:
        return loss, None
    delta = exponentials.div_(denominator[:, None])
    delta.scatter_add_(1, index, -own.float()[:, None])
    return loss, delta.mul_(mask.masked_fill(~active, 0)[:, None]).to(logits.dtype)


def _tile_gradients(hidden, weight, delta, dx, dw, *, accumulate):
    if hidden.is_cuda:
        from transformer_engine.pytorch.cpp_extensions import general_gemm

        if dx is not None:
            general_gemm(weight, delta, layout="NN", out_dtype=torch.float32, out=dx, grad=True)
        if dw is not None:
            general_gemm(hidden, delta, layout="NT", out_dtype=torch.float32, out=dw,
                         accumulate=accumulate, grad=True)
    else:
        if dx is not None:
            torch.mm(delta.float(), weight.float(), out=dx)
        if dw is not None:
            dw.addmm_(delta.float().T, hidden.float(), beta=int(accumulate))


class _DPVocabularyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, mask, group, chunk_rows):
        rank = group.rank()
        sources = _gather_sources(hidden, group)
        targets = _gather_sources(labels, group)
        masks = _gather_sources(mask, group)
        partial_dx = torch.empty_like(sources, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        source_dw = weight.new_empty((group.size(), *weight.shape)) if dw is not None else None
        row_losses = torch.empty_like(mask)
        need_grad = partial_dx is not None or dw is not None
        for source in range(group.size()):
            for start in range(0, hidden.size(0), chunk_rows):
                end = min(hidden.size(0), start + chunk_rows)
                x = sources[source, start:end]
                loss, delta = _loss_and_derivative(
                    _project(x, weight), targets[source, start:end], masks[source, start:end], group, need_grad,
                )
                if source == rank:
                    row_losses[start:end].copy_(loss)
                if need_grad:
                    dx = partial_dx[source, start:end] if partial_dx is not None else None
                    _tile_gradients(x, weight, delta, dx, dw, accumulate=start > 0)
                del delta
            if dw is not None:
                # The ordinary head converts each source rank's gradient to BF16
                # after all row chunks, before FSDP2 reduces it across DP.
                source_dw[source].copy_(dw)
        del sources, targets, masks, x, dw
        dx = None
        if partial_dx is not None:
            dx = torch.empty_like(hidden, dtype=torch.float32)
            dist.reduce_scatter_tensor(dx, partial_dx.flatten(0, 1), group=group)
            dx = dx.to(hidden.dtype)
        ctx.group = group
        ctx.mark_non_differentiable(row_losses)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(dx, source_dw)
        return row_losses, torch.sum(row_losses * mask)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _row_grad, scalar_grad):
        dx, source_dw = ctx.saved_tensors
        if scalar_grad is None:
            return None, None, None, None, None, None

        dw = None
        if source_dw is not None:
            # Match the existing eager head's upstream scaling and FSDP2 DP
            # mean. Megatron applies its global answer-token denominator later.
            scales = _gather_sources(scalar_grad.reshape(1), ctx.group)
            dw = torch.zeros_like(source_dw[0], dtype=torch.float32)
            for partial, scale in zip(source_dw, scales.unbind(), strict=True):
                dw.add_(partial * scale.squeeze(0))
            dw = dw.div_(ctx.group.size()).to(source_dw.dtype)
        return dx * scalar_grad if dx is not None else None, dw, None, None, None, None


@torch.compiler.disable
def project_dp_vocabulary(*, output_layer, hidden_states, labels, context, chunk_rows, expected_rows, **_):
    # Bypass the output module's forward hooks for this path only. to_local()
    # sends the gradient back to the original FSDP-managed DTensor parameter.
    weight = output_layer.weight
    if not isinstance(weight, DTensor) or weight.placements != (Shard(0),):
        raise RuntimeError("DP vocabulary head requires the native one-dimensional FSDP2 weight shard")
    group = weight.device_mesh.get_group()
    local_weight = weight.to_local()
    if weight.size(0) != group.size() * local_weight.size(0):
        raise RuntimeError("DP vocabulary head requires an evenly divisible padded vocabulary")
    if (hidden_states.ndim != 3 or labels.shape != hidden_states.shape[:2][::-1]
            or labels.shape != context.shape or labels.numel() != expected_rows or context.requires_grad
            or labels.dtype != torch.int64 or hidden_states.dtype != weight.dtype):
        raise ValueError("DP vocabulary head requires one fixed-shape label and mask per physical activation row")
    hidden = hidden_states.transpose(0, 1).reshape(expected_rows, -1)
    if not torch.is_grad_enabled():
        hidden, local_weight = hidden.detach(), local_weight.detach()
    rows, scalar = _DPVocabularyLoss.apply(
        hidden, local_weight, labels.reshape(-1), context.reshape(-1).float(), group, chunk_rows,
    )
    return rows.view_as(labels), scalar
