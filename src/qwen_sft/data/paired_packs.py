"""Combine two already-balanced fixed packs without repacking their contents."""

from collections import OrderedDict

import torch

from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths


def combine_fixed_packs(first: TokenBatch, second: TokenBatch) -> TokenBatch:
    """Concatenate two independently shifted 1xL packs and preserve every boundary."""
    packs = (first, second)
    width = first.input_ids.shape[-1]
    for pack in packs:
        if any(x.ndim != 2 or tuple(x.shape) != (1, width) for x in
               (pack.input_ids, pack.labels, pack.loss_mask)):
            raise ValueError("Expected equal-length fixed [1,L] token, label and mask tensors")
        if not pack.segment_lengths or min(pack.segment_lengths) < 1 or sum(pack.segment_lengths) != width:
            raise ValueError("Each pack must have complete, positive THD boundaries")
        if pack.logical_segment_lengths and (
            len(pack.logical_segment_lengths) != len(pack.segment_lengths)
            or any(not 0 < n <= w for n, w in zip(pack.logical_segment_lengths, pack.segment_lengths, strict=True))
        ):
            raise ValueError("Logical segment lengths must fit the original physical spans")
        if pack.image_grid_thw.ndim != 2 or pack.image_grid_thw.shape[1] != 3:
            raise ValueError("Expected [images,3] vision grid")
        if pack.position_ids is not None and tuple(pack.position_ids.shape) != (3, 1, width):
            raise ValueError("Expected packed [3,1,L] position ids")
    if (first.position_ids is None) != (second.position_ids is None):
        raise ValueError("Cannot mix packs with and without precomputed positions")
    if bool(first.logical_segment_lengths) != bool(second.logical_segment_lengths):
        raise ValueError("Cannot mix different packed offset layouts")
    lengths = SequenceLengths(*(getattr(first.lengths, name) + getattr(second.lengths, name)
                                for name in ("prompt", "answer", "image", "physical")))
    return TokenBatch(
        input_ids=torch.cat((first.input_ids, second.input_ids), dim=1),
        labels=torch.cat((first.labels, second.labels), dim=1),
        loss_mask=torch.cat((first.loss_mask, second.loss_mask), dim=1),
        pixel_values=torch.cat((first.pixel_values, second.pixel_values), dim=0),
        image_grid_thw=torch.cat((first.image_grid_thw, second.image_grid_thw), dim=0),
        lengths=lengths, segment_lengths=first.segment_lengths + second.segment_lengths,
        position_ids=(torch.cat((first.position_ids, second.position_ids), dim=-1)
                      if first.position_ids is not None else None),
        logical_segment_lengths=first.logical_segment_lengths + second.logical_segment_lengths,
        paired_vision_tokens=(first.lengths.image, second.lengths.image),
    )


class PairedFixedPackIterator:
    """Consume two original logical slots while exposing one THD model invocation."""

    def __init__(self, loader):
        self.loader = loader
        # Keep paired host objects alive for FixedBatchTransfer's identity cache.
        self._cache = OrderedDict()

    def __iter__(self):
        return self

    def __next__(self):
        first, second = next(self.loader), next(self.loader)
        key = (id(first), id(second))
        versions = tuple(t._version for batch in (first, second) for t in batch.as_dict().values())
        entry = self._cache.pop(key, None)
        if (entry is not None and entry[0] is first and entry[1] is second and entry[2] == versions
                and entry[4] == tuple(t._version for t in entry[3].as_dict().values())):
            self._cache[key] = entry
            return entry[3]
        result = combine_fixed_packs(first, second)
        self._cache[key] = (first, second, versions, result,
                            tuple(t._version for t in result.as_dict().values()))
        if len(self._cache) > 4:
            self._cache.popitem(last=False)
        return result
