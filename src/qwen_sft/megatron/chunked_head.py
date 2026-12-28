"""Full-vocabulary Qwen3.5 linear cross entropy with bounded BF16 logit storage."""

import torch


def _project(hidden, weight):
    if hidden.is_cuda:
        from transformer_engine.pytorch.cpp_extensions import general_gemm

        return general_gemm(weight, hidden, out_dtype=hidden.dtype, layout="TN")[0]
    return (hidden.float() @ weight.float().T).to(hidden.dtype)


def _stats(logits, target):
    if logits.is_cuda:
        from transformer_engine.pytorch.triton.cross_entropy import cross_entropy_forward

        # Pinned TE 2.22's single-rank softmax computes a maximum and shifted
        # exponential sum per row. overwrite_input makes saved_input alias logits.
        result = cross_entropy_forward(
            logits.unsqueeze(0), target.unsqueeze(0), label_smoothing=0.0, reduce_loss=False,
            dist_process_group=None, ignore_idx=-100, overwrite_input=True,
        )
        return result[2].unbind(dim=1)
    scores = logits.float()
    maximum = scores.amax(dim=1)
    return maximum, (scores - maximum[:, None]).exp().sum(dim=1)


def _tile_derivative(logits, stats, labels, upstream, start):
    width = logits.size(1)
    column = labels - start
    # Out-of-tile tokens have a softmax derivative in this tile. Keep them
    # distinct from globally ignored labels, whose entire derivative is zero.
    local = torch.where((column >= 0) & (column < width), column, width)
    local.masked_fill_(labels == -100, -100)
    if logits.is_cuda:
        from transformer_engine.pytorch.triton.cross_entropy import cross_entropy_backward

        return cross_entropy_backward(
            logits.unsqueeze(0), stats, local, None, upstream, label_smoothing=0.0,
            reduce_loss=False, rank=0, world_size=1, ignore_idx=-100,
        ).view_as(logits)
    maximum, denominator = stats.unbind(dim=1)
    delta = ((logits.float() - maximum[:, None]).exp() / denominator[:, None])
    match = (local >= 0) & (local < width)
    delta.scatter_add_(1, local.clamp(0, width - 1)[:, None], -match.float()[:, None])
    return (delta * upstream.masked_fill(local == -100, 0)[:, None]).to(logits.dtype)


class _ChunkedHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_rows):
        rows, vocab = hidden.size(0), weight.size(0)
        # chunk_rows sets the logit budget in equivalent full-vocabulary rows.
        # Use the SAME word stripes and GEMM shapes in forward and backward.
        alignment = 128 if hidden.is_cuda else 1
        chunks = (rows + chunk_rows - 1) // chunk_rows
        tile = min(vocab, ((vocab + chunks * alignment - 1) // (chunks * alignment)) * alignment)
        maximum = hidden.new_full((rows,), -torch.inf, dtype=torch.float32)
        denominator = hidden.new_zeros(rows, dtype=torch.float32)
        target_score = torch.full_like(denominator, -torch.inf)
        for start in range(0, vocab, tile):
            logits = _project(hidden, weight[start:start + tile])
            local = labels - start
            in_tile = (local >= 0) & (local < logits.size(1))
            safe_index = local.clamp(0, logits.size(1) - 1)
            value = logits.gather(1, safe_index[:, None]).flatten().float()
            target_score = torch.where(in_tile, value, target_score)
            local_max, local_sum = _stats(logits, safe_index)
            new_max = torch.maximum(maximum, local_max)
            denominator = denominator * (maximum - new_max).exp() + local_sum * (local_max - new_max).exp()
            maximum = new_max
            del logits
        stats = torch.stack((maximum, denominator), dim=1)
        ctx.save_for_backward(hidden, weight, labels, stats)
        ctx.tile = tile
        loss = -(target_score - maximum - denominator.log())
        return loss.masked_fill(labels == -100, 0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        hidden, weight, labels, stats = ctx.saved_tensors
        vocab, tile = weight.size(0), ctx.tile
        # Each word tile reduces over ALL tokens in FP32 before converting its
        # dW to BF16. No per-token chunk rounding or full FP32 dW allocation.
        dx = torch.empty_like(hidden, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        for start in range(0, vocab, tile):
            stripe = weight[start:start + tile]
            delta = _tile_derivative(_project(hidden, stripe), stats, labels, upstream, start)
            if hidden.is_cuda:
                from transformer_engine.pytorch.cpp_extensions import general_gemm

                if dx is not None:
                    general_gemm(stripe, delta, layout="NN", out_dtype=torch.float32, out=dx,
                                 accumulate=start > 0, grad=True)
                if dw is not None:
                    partial = general_gemm(hidden, delta, layout="NT", out_dtype=torch.float32, grad=True)[0]
            else:
                if dx is not None:
                    dx.addmm_(delta.float(), stripe.float(), beta=int(start > 0))
                if dw is not None:
                    partial = delta.float().T @ hidden.float()
            if dw is not None:
                dw[start:start + tile].copy_(partial)
                del partial
            del delta
        return dx.to(hidden.dtype) if dx is not None else None, dw, None, None


def chunked_head_loss(hidden, weight, labels, chunk_rows):
    """Return one FP32 cross entropy per row, including rows with zero loss weight."""
    if (hidden.ndim != 2 or weight.ndim != 2 or labels.shape != (hidden.size(0),)
            or hidden.size(1) != weight.size(1) or not hidden.size(0) or not weight.size(0)
            or type(chunk_rows) is not int or chunk_rows < 1):
        raise ValueError("Chunked head requires compatible nonempty matrices, one label per row, and positive chunk_rows")
    if (hidden.dtype != weight.dtype or hidden.dtype not in (torch.float32, torch.bfloat16)
            or labels.dtype != torch.int64 or hidden.device != weight.device or hidden.device != labels.device
            or (hidden.is_cuda and hidden.dtype != torch.bfloat16)):
        raise ValueError("Chunked head requires co-located BF16 inputs and int64 labels (CPU also supports FP32)")
    return _ChunkedHeadLoss.apply(hidden.contiguous(), weight.contiguous(), labels.contiguous(), chunk_rows)


@torch.compiler.disable
def project_chunked(head, hidden_states, labels, *, chunk_rows):
    # Megatron supplies [S,B,H] and already-shifted labels [B,S].
    hidden = hidden_states.transpose(0, 1).reshape(labels.numel(), -1)
    return chunked_head_loss(hidden, head.weight, labels.reshape(-1), chunk_rows).view_as(labels)
