"""Align next-token supervision and assemble native multimodal microbatches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .action_text import CHAT_END_ID
from .conversation import (
    EncodedSFT,
    IGNORE_INDEX,
    IMAGE_TOKEN_ID,
    PAD_ID,
    SequenceLengths,
    VIDEO_TOKEN_ID,
    VISION_START_ID,
)

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class TokenBatch:
    input_ids: Tensor
    labels: Tensor
    loss_mask: Tensor
    pixel_values: Tensor
    image_grid_thw: Tensor
    lengths: SequenceLengths
    # Physical THD spans, including short padding-only segments. Empty for unpacked input.
    segment_lengths: tuple[int, ...] = ()
    position_ids: Tensor | None = None
    # Per-segment valid prefix lengths when the physical THD strides include alignment.
    logical_segment_lengths: tuple[int, ...] = ()
    # Diagnostic-only metadata identifying the two original pack vision spans.
    paired_vision_tokens: tuple[int, ...] = ()

    @property
    def padding_tokens(self) -> int:
        return self.input_ids.shape[1] - self.lengths.physical

    def as_dict(self) -> dict[str, Tensor]:
        tensors = {
            "input_ids": self.input_ids,
            "labels": self.labels,
            "loss_mask": self.loss_mask,
            "pixel_values": self.pixel_values,
            "image_grid_thw": self.image_grid_thw,
        }
        if self.position_ids is not None:
            tensors["position_ids"] = self.position_ids
        return tensors


def _packed_mrope_positions(input_ids, image_grid_thw, segments, logical_segments):
    from megatron.bridge.models.qwen.qwen3.modeling.rope import get_rope_index

    from qwen_sft.megatron.packing import action58_packed_seq_params

    # Qwen3.5 inherits Qwen3VLModel.forward; Qwen4ExpVLModel calls the same helper.
    # The encoder validates the image token IDs and spatial merge size for both.
    params = action58_packed_seq_params(input_ids, segments, logical_segment_lengths=logical_segments)
    position_ids, _ = get_rope_index(
        2, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_START_ID, input_ids,
        image_grid_thw=image_grid_thw, packed_seq_params=params,
    )
    return position_ids


def collate_one(encoded: EncodedSFT) -> TokenBatch:
    """Align each input token with the following supervised token, if any."""
    import torch

    ids = torch.tensor(encoded.input_ids, dtype=torch.long)
    targets = torch.tensor(encoded.targets, dtype=torch.long)
    lengths = encoded.lengths
    if len(ids) != len(targets) or lengths.physical != len(ids) - 1:
        raise ValueError("native tokens and targets must have equal length before shifting")
    answer_end = lengths.prompt + lengths.answer
    if not 0 < lengths.prompt < answer_end < len(ids) or lengths.answer < 2:
        raise ValueError("answer span must follow the user prompt and precede the trailing role separator")
    expected = torch.zeros_like(targets, dtype=torch.bool)
    expected[lengths.prompt:answer_end] = True
    supervised = targets.ne(IGNORE_INDEX)
    if (
        not torch.equal(supervised, expected)
        or not torch.equal(targets[supervised], ids[supervised])
        or targets[answer_end - 1] != CHAT_END_ID
        or bool(supervised[ids.eq(IMAGE_TOKEN_ID)].any())
    ):
        raise ValueError("misaligned SFT supervision span")
    target = targets[1:]
    mask = supervised[1:]
    return TokenBatch(
        ids[:-1].unsqueeze(0),
        target.masked_fill(~mask, 0).unsqueeze(0),
        mask.to(torch.float32).unsqueeze(0),
        encoded.pixel_values,
        encoded.image_grid_thw,
        lengths,
    )


def collate_microbatch(
    batches: Sequence[TokenBatch], *,
    padding_length: int | None = None,
    max_segment_length: int | None = None,
    precompute_mrope: bool = False,
    pack_segment_alignment: int = 1,
    compact_pack_padding: bool = False,
) -> TokenBatch:
    """Pack independently shifted documents and right-pad their physical spans."""
    import torch

    if not batches or any(
        batch.segment_lengths or batch.logical_segment_lengths or batch.padding_tokens or batch.input_ids.shape != (1, batch.lengths.physical)
        for batch in batches
    ):
        raise ValueError("Microbatch collation expects unpadded, independently shifted samples")
    lengths = SequenceLengths(
        sum(batch.lengths.prompt for batch in batches),
        sum(batch.lengths.answer for batch in batches),
        sum(batch.lengths.image for batch in batches),
        sum(batch.lengths.physical for batch in batches),
    )
    alignment = pack_segment_alignment
    if type(alignment) is not int or alignment not in (1, 4):
        raise ValueError("pack_segment_alignment must be 1 or 4")
    if alignment > 1 and (padding_length is None or padding_length % alignment or max_segment_length is None
                          or max_segment_length % alignment):
        raise ValueError("Aligned packing requires aligned fixed pack and maximum segment lengths")
    raw_lengths = tuple(batch.lengths.physical for batch in batches)
    if max_segment_length is not None and (
        type(max_segment_length) is not int or max_segment_length < 1 or max(raw_lengths) > max_segment_length
    ):
        raise ValueError("A sample exceeds the packed segment length limit")
    widths = tuple(n + (-n % alignment) for n in raw_lengths)
    gaps = tuple(w - n for w, n in zip(widths, raw_lengths, strict=True))
    tail = 0 if padding_length is None else padding_length - sum(widths)
    if tail < 0:
        raise ValueError("The full microbatch exceeds its fixed padding length")
    if len(batches) == 1 and not tail and max_segment_length is None and not precompute_mrope:
        return batches[0]

    def assemble(name, value):
        pieces = []
        for batch, gap in zip(batches, gaps, strict=True):
            tensor = getattr(batch, name)
            pieces.append(torch.nn.functional.pad(tensor, (0, gap), value=value) if gap else tensor)
        combined = torch.cat(pieces, dim=1)
        return torch.nn.functional.pad(combined, (0, tail), value=value) if tail else combined

    input_ids = assemble("input_ids", PAD_ID)
    labels = assemble("labels", 0)
    loss_mask = assemble("loss_mask", 0)
    segments = widths if len(batches) > 1 or max_segment_length is not None else ()
    dummy_widths = ()
    if segments and tail:
        # Partition the unoccupied suffix into positive, bounded THD segments.
        # Their labels and loss mask are zero; the native Bridge requires positive logical lengths.
        units = tail // alignment
        count = min(len(segments), units)
        if max_segment_length is not None:
            count = max(count, (tail + max_segment_length - 1) // max_segment_length)
        if compact_pack_padding:
            # Use single-chunk GDN spans while preserving the maximum real document length.
            cap = min(64, max(segments))
            full, remainder = divmod(tail, cap)
            if full + (remainder > 0) < count:
                dummy_widths = (cap,) * full + ((remainder,) if remainder else ())
        if not dummy_widths:
            width, extra = divmod(units, count)
            dummy_widths = ((width + 1) * alignment,) * extra + (width * alignment,) * (count - extra)
        segments += dummy_widths
    logical_segments = raw_lengths + dummy_widths if alignment > 1 else ()
    image_grid_thw = torch.cat([batch.image_grid_thw for batch in batches])
    position_ids = (
        _packed_mrope_positions(input_ids, image_grid_thw, segments, logical_segments) if precompute_mrope else None
    )
    return TokenBatch(
        input_ids, labels, loss_mask,
        torch.cat([batch.pixel_values for batch in batches]),
        image_grid_thw, lengths, segments, position_ids, logical_segments,
    )
