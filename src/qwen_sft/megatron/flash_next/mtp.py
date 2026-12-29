"""MTP input alignment and four-stream fusion for packed Flash-Next batches.

These building blocks do not attach an MTP decoder or output head. Embeddings
must already contain merged image features at image-token positions.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ShiftedMTPInputs:
    embeddings: torch.Tensor
    labels: torch.Tensor
    loss_mask: torch.Tensor
    next_input_valid: torch.Tensor


def shift_mtp_inputs(embeddings: torch.Tensor, labels: torch.Tensor, loss_mask: torch.Tensor,
                     segment_lengths: list[int] | tuple[int, ...], *,
                     valid_lengths: list[int] | tuple[int, ...] | None = None) -> ShiftedMTPInputs:
    """Move next input and already-shifted targets left within each real segment.

    Input shapes are [T, hidden], [T], [T]. Segment lengths cover all physical
    slots. Valid lengths, when supplied, indicate each segment's real prefix.
    ``labels[t]`` already denotes token t+1, so the MTP target is labels[t+1].
    No word embedding lookup is done here: image features follow the same shift.
    """
    if embeddings.ndim != 2 or labels.ndim != 1 or loss_mask.ndim != 1:
        raise ValueError("expected embeddings [T,D] and labels/mask [T]")
    lengths = tuple(segment_lengths)
    valid = tuple(valid_lengths) if valid_lengths is not None else lengths
    if (not lengths or len(lengths) != len(valid)
            or any(type(n) is not int or n < 0 for n in lengths + valid)
            or any(v > n for v, n in zip(valid, lengths))
            or sum(lengths) != embeddings.shape[0]
            or labels.shape[0] != embeddings.shape[0] or loss_mask.shape[0] != embeddings.shape[0]):
        raise ValueError("invalid packed segment lengths")
    if labels.device != embeddings.device or loss_mask.device != embeddings.device:
        raise ValueError("input tensors must share a device")
    next_embeddings, next_labels, next_masks, valid_masks = [], [], [], []
    offset = 0
    for physical, real in zip(lengths, valid):
        pairs = max(0, real - 1)
        padding = physical - pairs
        next_embeddings.append(torch.cat((embeddings[offset + 1:offset + 1 + pairs],
                                          embeddings.new_zeros((padding, embeddings.shape[1]))), dim=0))
        next_labels.append(torch.cat((labels[offset + 1:offset + 1 + pairs], labels.new_zeros(padding))))
        next_masks.append(torch.cat((loss_mask[offset + 1:offset + 1 + pairs], loss_mask.new_zeros(padding))))
        valid_masks.append(torch.cat((torch.ones(pairs, dtype=torch.bool, device=embeddings.device),
                                      torch.zeros(padding, dtype=torch.bool, device=embeddings.device))))
        offset += physical
    return ShiftedMTPInputs(torch.cat(next_embeddings), torch.cat(next_labels), torch.cat(next_masks),
                            torch.cat(valid_masks))


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Gemma RMSNorm with raw checkpoint gamma, using an FP32 reduction.

    ``weight`` is the unmodified checkpoint tensor, so the scale is 1 + weight.
    Passing weights already adjusted by a loader would apply the offset twice.
    FP64 input keeps FP64 calculations for numerical gradient tests.
    """
    if x.ndim < 1 or weight.ndim != 1 or x.shape[-1] != weight.numel():
        raise ValueError("norm weight must match the entire final dimension")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("epsilon must be positive and finite")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    y = x.to(dtype)
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return (y * (1.0 + weight.to(dtype))).to(x.dtype)


class GemmaRMSNorm(nn.Module):
    """A learnable raw-gamma norm with the checkpoint-compatible weight name."""

    def __init__(self, size: int, *, eps: float, dtype=None, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, dtype=dtype, device=device))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gemma_rms_norm(x, self.weight, self.eps)


class MTPInputFusion(nn.Module):
    """Normalize flattened trunk streams and fuse the following input embedding.

    Parameters use the four HF names under ``mtp`` and expect raw Gemma gamma.
    The surrounding model is responsible for mapping and FSDP ownership.
    """

    def __init__(self, hidden_size: int, *, hc_count: int = 4, eps: float = 1e-6,
                 dtype: torch.dtype | None = None, device=None):
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1 or type(hc_count) is not int or hc_count < 1:
            raise ValueError("hidden size and stream count must be positive integers")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("epsilon must be positive and finite")
        self.hidden_size, self.hc_count, self.eps = hidden_size, hc_count, eps
        self.pre_fc_norm_embedding = GemmaRMSNorm(hidden_size, eps=eps, dtype=dtype, device=device)
        self.pre_fc_norm_hidden = GemmaRMSNorm(hc_count * hidden_size, eps=eps, dtype=dtype, device=device)
        self.fc_embedding = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype, device=device)
        self.fc_hidden = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype, device=device)

    def forward(self, hidden_states: torch.Tensor, next_embeddings: torch.Tensor) -> torch.Tensor:
        if (hidden_states.ndim < 2 or next_embeddings.ndim != hidden_states.ndim
                or hidden_states.shape[:-1] != next_embeddings.shape[:-1]
                or hidden_states.shape[-1] != self.hc_count * self.hidden_size
                or next_embeddings.shape[-1] != self.hidden_size):
            raise ValueError("expected equal leading shapes with hc_count*hidden and hidden widths")
        hidden = self.pre_fc_norm_hidden(hidden_states)
        hidden = hidden.reshape(*hidden.shape[:-1], self.hc_count, self.hidden_size)
        hidden = F.linear(hidden.to(self.fc_hidden.weight.dtype), self.fc_hidden.weight)
        embeddings = self.pre_fc_norm_embedding(next_embeddings)
        embeddings = F.linear(embeddings.to(self.fc_embedding.weight.dtype), self.fc_embedding.weight)
        return (hidden + embeddings.unsqueeze(-2)).flatten(-2).to(hidden_states.dtype)
