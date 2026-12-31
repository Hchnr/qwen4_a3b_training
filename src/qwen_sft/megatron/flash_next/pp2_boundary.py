"""Experimental PP2 boundary and local auxiliary-loss backward.

This module does not enable PP2 in the training recipe.  The boundary carries
the four residual streams and original fused visual/text embedding as two
ordinary BF16 pipeline tensors.  Stage-zero QSA losses stay on their original
graph and are injected into the same backward as the returned boundary grads;
they are not cast to BF16 or silently omitted.
"""

from __future__ import annotations

import math
import types
from typing import NamedTuple

import torch


class PP2Stage0Output(NamedTuple):
    """Flat FSDP-visible outputs for the 24-layer first stage.

    Construct ``PP2Boundary`` only *after* the FSDP-wrapped forward returns:
    an unregistered list subclass is a leaf to PyTorch's pytree traversal and
    must not hide graph outputs from Megatron FSDP's hooks.
    """

    hidden: torch.Tensor
    embedding: torch.Tensor
    qsa_0: torch.Tensor
    qsa_1: torch.Tensor
    qsa_2: torch.Tensor
    qsa_3: torch.Tensor
    qsa_4: torch.Tensor
    qsa_5: torch.Tensor

    @property
    def qsa_sums(self):
        return tuple(self[2:])


def qsa_numerator_coefficients(*, ce_tokens, qsa_tokens, indices, qsa_weight=0.01):
    """Coefficients for the existing 13-layer numerator before token division."""
    counts, indices = tuple(qsa_tokens), tuple(indices)
    if type(ce_tokens) is not int or ce_tokens <= 0:
        raise ValueError('global CE token count must be positive')
    if (len(counts) != 13 or any(type(x) is not int or x < 0 for x in counts)
            or len(indices) != len(set(indices))
            or any(type(i) is not int or i < 0 or i >= 13 for i in indices)
            or not math.isfinite(qsa_weight) or qsa_weight < 0):
        raise ValueError('invalid global QSA counts, indices or weight')
    return tuple((qsa_weight / 13) * ce_tokens / counts[i] if counts[i] else 0.0
                 for i in indices)


class PP2Boundary(list):
    """Two transport tensors plus graph-local scalar QSA losses.

    ``device`` supports the pinned Megatron MoE loss-scale setup, which asks
    output objects for their device before its non-interleaved schedule sends
    the list.  Only the two list items are sent over P2P; the scalars stay on
    stage zero and are consumed exactly once by ``pp2_backward_step``.
    """

    def __init__(self, hidden, embedding, *, qsa_sums, qsa_coefficients):
        sums, coefficients = tuple(qsa_sums), tuple(qsa_coefficients)
        if (not isinstance(hidden, torch.Tensor) or not isinstance(embedding, torch.Tensor)
                or hidden.ndim != 3 or embedding.ndim != 3
                or hidden.shape[:2] != embedding.shape[:2]
                or hidden.shape[-1] != 4 * embedding.shape[-1]
                or hidden.dtype != embedding.dtype or hidden.device != embedding.device
                or len(sums) != len(coefficients) or not sums
                or any(not isinstance(x, torch.Tensor) or x.ndim != 0
                       or x.device != hidden.device or not x.requires_grad for x in sums)
                or any(not math.isfinite(x) or x < 0 for x in coefficients)):
            raise ValueError('invalid PP2 boundary or local QSA losses')
        super().__init__((hidden, embedding))
        self.qsa_sums = sums
        self.qsa_coefficients = coefficients
        self.consumed = False

    @property
    def device(self):
        return self[0].device


def make_pp2_boundary(output, *, ce_tokens, qsa_tokens, qsa_weight=0.01):
    """Wrap the six actual stage-zero QSA outputs after FSDP traversal."""
    if not isinstance(output, PP2Stage0Output):
        raise TypeError('expected flat stage-zero model output')
    coefficients = qsa_numerator_coefficients(ce_tokens=ce_tokens, qsa_tokens=qsa_tokens,
                                               indices=range(6), qsa_weight=qsa_weight)
    return PP2Boundary(output.hidden, output.embedding, qsa_sums=output.qsa_sums,
                       qsa_coefficients=coefficients)


def adjust_pp2_tensor_shapes(recv_shapes, send_shapes, *, hidden_size):
    """Replace the pinned fixed [S,B,H] shape by [S,B,4H] and [S,B,H]."""
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError('PP2 hidden size must be positive')
    if (not isinstance(recv_shapes, list) or not isinstance(send_shapes, list)
            or len(recv_shapes) != 1 or recv_shapes != send_shapes):
        raise ValueError('PP2 requires identical fixed-size receive and send shapes')
    shape = recv_shapes[0]
    if (not isinstance(shape, (tuple, list)) or len(shape) != 3
            or any(type(n) is not int or n < 1 for n in shape)
            or shape[-1] != hidden_size or shape[1] != 1):
        raise ValueError('PP2 requires a fixed [S,1,H] base shape')
    sequence, batch, _ = shape
    actual = [(sequence, batch, 4 * hidden_size), (sequence, batch, hidden_size)]
    return list(actual), list(actual)


def flatten_pp2_forward_result(original, *args, **kwargs):
    """Remove only Megatron's extra output list, retaining the sidecar object."""
    output, tokens = original(*args, **kwargs)
    if isinstance(output, list) and len(output) == 1 and isinstance(output[0], PP2Boundary):
        output = output[0]
    return output, tokens


def pp2_backward_step(input_tensor, output_tensor, output_tensor_grad, config):
    """Backpropagate both boundary gradients and stage-zero QSA losses.

    Last-stage scalar loss remains supported.  This research implementation
    explicitly rejects output deallocation, loss scaling and timers until
    those paths have independent pipeline contracts.
    """
    if (config.deallocate_pipeline_outputs or config.grad_scale_func is not None
            or config.timers is not None or not config.calculate_per_token_loss):
        raise ValueError('unsupported PP2 schedule or loss scaling')
    unwrap = not isinstance(input_tensor, list)
    inputs = [input_tensor] if unwrap else input_tensor
    outputs = output_tensor if isinstance(output_tensor, list) else [output_tensor]
    grads = output_tensor_grad if isinstance(output_tensor_grad, list) else [output_tensor_grad]
    if len(outputs) != len(grads) or len(outputs) not in (1, 2):
        raise ValueError('PP2 output/gradient arity mismatch')
    for x in inputs:
        if x is not None:
            x.retain_grad()
    if not all(isinstance(x, torch.Tensor) and x.requires_grad for x in outputs):
        raise ValueError('PP2 outputs must be differentiable tensors')
    if len(outputs) == 2 and any(g is None for g in grads):
        raise ValueError('both PP2 boundary gradients are required')
    if isinstance(output_tensor, PP2Boundary):
        if output_tensor.consumed:
            raise RuntimeError('PP2 boundary QSA losses already consumed')
        output_tensor.consumed = True
        outputs = [*outputs, *output_tensor.qsa_sums]
        grads = [*grads, *(x.new_tensor(c) for x, c in
                           zip(output_tensor.qsa_sums, output_tensor.qsa_coefficients, strict=True))]
    torch.autograd.backward(outputs, grad_tensors=grads)
    result = [None if x is None else x.grad for x in inputs]
    return result[0] if unwrap else result


def make_pp2_schedule():
    """Clone pinned 1F1B schedule globals; do not mutate Megatron or PP1."""
    from megatron.core.pipeline_parallel import schedules

    original = schedules.forward_backward_pipelining_without_interleaving
    private_globals = dict(original.__globals__)
    original_forward = schedules.forward_step
    private_globals['forward_step'] = lambda *a, **kw: flatten_pp2_forward_result(original_forward, *a, **kw)
    private_globals['backward_step'] = pp2_backward_step
    adapted = types.FunctionType(original.__code__, private_globals, original.__name__,
                                 original.__defaults__, original.__closure__)
    adapted.__kwdefaults__ = original.__kwdefaults__
    return adapted
