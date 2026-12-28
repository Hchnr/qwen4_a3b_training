"""Full-vocabulary token-chunked Action58 loss with eager gradients for its masked sum."""

import torch
import torch.nn.functional as F

from .chunked_head import _project


def _loss_and_derivative(logits, labels, mask, need_grad):
    if logits.is_cuda:
        from transformer_engine.pytorch.triton.cross_entropy import cross_entropy_backward, cross_entropy_forward

        loss, saved, stats, target, count, rank, world, _ = cross_entropy_forward(
            logits.unsqueeze(0), labels.unsqueeze(0), label_smoothing=0., reduce_loss=False,
            dist_process_group=None, ignore_idx=-100, overwrite_input=True,
        )
        delta = None
        if need_grad:
            delta = cross_entropy_backward(
                saved, stats, target, count, mask, label_smoothing=0., reduce_loss=False,
                rank=rank, world_size=world, ignore_idx=-100,
            ).view_as(logits)
        return loss.flatten(), delta
    scores = logits.float()
    losses = F.cross_entropy(scores, labels, reduction="none", ignore_index=-100)
    if not need_grad:
        return losses, None
    active = labels != -100
    gradient = scores.softmax(dim=1)
    gradient.scatter_add_(1, labels.masked_fill(~active, 0)[:, None], -active.float()[:, None])
    return losses, (gradient * mask.masked_fill(~active, 0)[:, None]).to(logits.dtype)


class _MaskedHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, mask, chunk_rows):
        dx = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        row_losses = torch.empty_like(mask, dtype=torch.float32)
        need_grad = dx is not None or dw is not None
        for start in range(0, hidden.size(0), chunk_rows):
            end = min(hidden.size(0), start + chunk_rows)
            x = hidden[start:end]
            loss, delta = _loss_and_derivative(_project(x, weight), labels[start:end], mask[start:end], need_grad)
            row_losses[start:end].copy_(loss)
            if need_grad and hidden.is_cuda:
                from transformer_engine.pytorch.cpp_extensions import general_gemm

                if dx is not None:
                    general_gemm(weight, delta, layout="NN", out_dtype=hidden.dtype, out=dx[start:end], grad=True)
                if dw is not None:
                    general_gemm(x, delta, layout="NT", out_dtype=torch.float32, out=dw,
                                 accumulate=start > 0, grad=True)
            elif need_grad:
                if dx is not None:
                    dx[start:end].copy_(delta.float() @ weight.float())
                if dw is not None:
                    dw.addmm_(delta.float().T, x.float(), beta=int(start > 0))
            del delta
        # Only the scalar represents a differentiable objective. The full-row
        # losses travel to Megatron's original count, rerun checks and reporting.
        ctx.mark_non_differentiable(row_losses)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(dx, dw.to(weight.dtype) if dw is not None else None)
        return row_losses, torch.sum(row_losses * mask)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _row_grad, scalar_grad):
        dx, dw = ctx.saved_tensors
        if scalar_grad is None:
            return None, None, None, None, None
        return (dx * scalar_grad if dx is not None else None,
                dw * scalar_grad if dw is not None else None, None, None, None)


def masked_head_loss(hidden, weight, labels, mask, chunk_rows):
    """Compute every FP32 CE value and the scalar dot product with the fixed mask."""
    if (hidden.ndim != 2 or weight.ndim != 2 or hidden.size(1) != weight.size(1)
            or labels.shape != (hidden.size(0),) or mask.shape != labels.shape or mask.requires_grad
            or not hidden.size(0) or not weight.size(0) or type(chunk_rows) is not int or chunk_rows < 1):
        raise ValueError(
            "Masked head requires nonempty matrices, one fixed loss weight and label per row, and positive chunk_rows"
        )
    if (hidden.dtype != weight.dtype or hidden.dtype not in (torch.bfloat16, torch.float32)
            or labels.dtype != torch.int64 or not (hidden.device == weight.device == labels.device == mask.device)
            or (hidden.is_cuda and hidden.dtype != torch.bfloat16)):
        raise ValueError("Masked head requires co-located BF16 inputs and int64 labels (CPU also supports FP32)")
    if not torch.is_grad_enabled():
        hidden, weight = hidden.detach(), weight.detach()
    return _MaskedHeadLoss.apply(
        hidden.contiguous(), weight.contiguous(), labels.contiguous(), mask.float().contiguous(), chunk_rows,
    )


@torch.compiler.disable
def project_masked(head, hidden_states, labels, *, mask, chunk_rows):
    hidden = hidden_states.transpose(0, 1).reshape(labels.numel(), -1)
    rows, scalar = masked_head_loss(hidden, head.weight, labels.reshape(-1), mask.reshape(-1), chunk_rows)
    return rows.view_as(labels), scalar
