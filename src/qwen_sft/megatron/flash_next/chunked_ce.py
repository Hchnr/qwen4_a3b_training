"""Opt-in, bounded-temporary native CE for Flash-Next TP1 diagnostics.

Each head retains its BF16 projected logits and matching labels. A dense head
projects every physical row; a fixed-slot head keeps every supervised row and
may also project masked dummy rows. Native Megatron CE is evaluated on sequence
chunks; backward recomputes each chunk with the very same backend so the FP32
softmax is never saved for the whole sequence. This is first-order training
only, not a different loss or a claim about peak allocator usage without a real
GPU measurement.
"""
import os

import torch


def configured_chunk_rows(environ=None):
    value = (os.environ if environ is None else environ).get('QWEN_FLASH_CE_CHUNK_TOKENS')
    if value is None:
        return None
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise ValueError('QWEN_FLASH_CE_CHUNK_TOKENS must be a positive decimal integer')
    rows = int(value)
    if not 1 <= rows <= 16384:
        raise ValueError('QWEN_FLASH_CE_CHUNK_TOKENS must be between 1 and 16384')
    return rows


class _ChunkedNativeCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, native_loss, chunk_rows):
        if (logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != (labels.shape[1], labels.shape[0])
                or logits.dtype != torch.bfloat16 or labels.dtype != torch.int64
                or logits.device != labels.device or logits.shape[0] == 0
                or type(chunk_rows) is not int or chunk_rows < 1 or not callable(native_loss)):
            raise ValueError('chunked native CE requires nonempty BF16 [S,B,V] logits and int64 [B,S] labels')
        ctx.save_for_backward(logits, labels)
        ctx.native_loss, ctx.chunk_rows = native_loss, chunk_rows
        ctx.device_type = logits.device.type
        ctx.autocast_enabled = torch.is_autocast_enabled(ctx.device_type)
        ctx.autocast_dtype = torch.get_autocast_dtype(ctx.device_type)
        parts = []
        for start in range(0, logits.shape[0], chunk_rows):
            stop = min(start + chunk_rows, logits.shape[0])
            piece = native_loss(labels[:, start:stop], logits[start:stop])
            if not isinstance(piece, torch.Tensor) or piece.shape != labels[:, start:stop].shape:
                raise RuntimeError('native CE returned an unexpected shape')
            parts.append(piece)
        return torch.cat(parts, dim=1)

    @staticmethod
    def backward(ctx, loss_grad):
        if torch.is_grad_enabled():
            raise RuntimeError('chunked native CE does not support higher-order gradients')
        logits, labels = ctx.saved_tensors
        if loss_grad.shape != labels.shape:
            raise RuntimeError('chunked native CE received an invalid output gradient')
        result = torch.empty_like(logits)
        for start in range(0, logits.shape[0], ctx.chunk_rows):
            stop = min(start + ctx.chunk_rows, logits.shape[0])
            with torch.enable_grad(), torch.autocast(device_type=ctx.device_type,
                    enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype):
                part = logits[start:stop].detach().requires_grad_(True)
                loss = ctx.native_loss(labels[:, start:stop], part)
                (grad,) = torch.autograd.grad(loss, part, grad_outputs=loss_grad[:, start:stop],
                                              retain_graph=False, create_graph=False)
            result[start:stop].copy_(grad)
        return result, None, None, None


def chunked_native_ce(language, labels, logits, chunk_rows):
    if getattr(language.config, 'tensor_model_parallel_size', 1) != 1:
        raise ValueError('chunked native CE is currently restricted to TP1')
    return _ChunkedNativeCE.apply(logits, labels, language.compute_language_model_loss, chunk_rows)
