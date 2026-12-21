"""Single-pair CPU batch with one next-token shift."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .action_text import CHAT_END_ID
from .conversation import EncodedSFT, IGNORE_INDEX, IMAGE_TOKEN_ID, SequenceLengths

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

    def as_dict(self) -> dict[str, Tensor]:
        return {
            "input_ids": self.input_ids,
            "labels": self.labels,
            "loss_mask": self.loss_mask,
            "pixel_values": self.pixel_values,
            "image_grid_thw": self.image_grid_thw,
        }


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
