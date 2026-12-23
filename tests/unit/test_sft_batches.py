import pytest

torch = pytest.importorskip("torch")

from qwen4_train.sft.action_text import CHAT_END_ID
from qwen4_train.sft.collate import collate_microbatch, collate_one
from qwen4_train.sft.conversation import EncodedSFT, IGNORE_INDEX, IMAGE_TOKEN_ID, PAD_ID, SequenceLengths


def sample(image_rows, answer):
    patches = image_rows * 2
    image_tokens = patches // 4
    prefix = (10, 248053, *(IMAGE_TOKEN_ID,) * image_tokens, 248054, 20)
    ids = (*prefix, answer, CHAT_END_ID, 30)
    return collate_one(EncodedSFT(
        ids, ((IGNORE_INDEX,) * len(prefix)) + (answer, CHAT_END_ID, IGNORE_INDEX),
        torch.full((patches, 2), float(answer)), torch.tensor([[1, image_rows, 2]]),
        (16 * image_rows, 32), SequenceLengths(len(prefix), 2, image_tokens, len(ids) - 1),
    ))


def test_multimodal_pack_preserves_shifted_targets_grid_order_and_padding_boundary():
    first, second = sample(2, 40), sample(4, 50)
    lengths = (first.lengths.physical, second.lengths.physical)
    total = sum(lengths)
    packed = collate_microbatch((first, second), padding_length=total + 3)
    assert packed.segment_lengths == (*lengths, 2, 1)
    assert packed.padding_tokens == 3
    assert (packed.lengths.physical, packed.lengths.answer, packed.lengths.image) == (total, 4, 3)
    assert packed.image_grid_thw.tolist() == [[1, 2, 2], [1, 4, 2]]
    torch.testing.assert_close(packed.pixel_values, torch.cat((first.pixel_values, second.pixel_values)))
    for field in ("input_ids", "labels", "loss_mask"):
        combined = getattr(packed, field)
        assert torch.equal(combined[:, :lengths[0]], getattr(first, field))
        assert torch.equal(combined[:, lengths[0]:total], getattr(second, field))
    assert packed.input_ids[0, total:].tolist() == [PAD_ID] * 3
    assert packed.labels[packed.loss_mask.bool()].tolist() == [40, CHAT_END_ID, 50, CHAT_END_ID]
    assert not packed.loss_mask[0, total:].any() and not packed.labels[0, total:].any()

    pad_only = collate_microbatch((first,), padding_length=total)
    assert pad_only.segment_lengths == ()
    assert pad_only.padding_tokens == lengths[1]
    assert pad_only.labels[pad_only.loss_mask.bool()].tolist() == [40, CHAT_END_ID]
    assert collate_microbatch((first, second)).segment_lengths == lengths
    short_inputs = collate_microbatch((first, second), padding_length=4096)
    assert max(short_inputs.segment_lengths) <= 2048
    with pytest.raises(ValueError, match="exceeds"):
        collate_microbatch((first, second), padding_length=total - 1)


def test_variable_pack_keeps_one_document_and_padding_in_bounded_segments():
    first = sample(2, 40)
    physical = first.lengths.physical
    batch = collate_microbatch((first,), padding_length=32, max_segment_length=physical)
    assert batch.segment_lengths[0] == physical
    assert sum(batch.segment_lengths) == 32 and max(batch.segment_lengths) == physical
    assert batch.padding_tokens == 32 - physical
    assert batch.labels[batch.loss_mask.bool()].tolist() == [40, CHAT_END_ID]
    assert not batch.loss_mask[0, physical:].any()
    exact = collate_microbatch((first,), padding_length=physical, max_segment_length=physical)
    assert exact.segment_lengths == (physical,)
    with pytest.raises(ValueError, match="segment length"):
        collate_microbatch((first,), padding_length=32, max_segment_length=physical - 1)
