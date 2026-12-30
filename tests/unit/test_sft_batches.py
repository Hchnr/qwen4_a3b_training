import os

import pytest

torch = pytest.importorskip("torch")

from qwen_sft.sft.action_text import CHAT_END_ID
from qwen_sft.sft.collate import collate_microbatch, collate_one
from qwen_sft.sft.conversation import (
    EncodedSFT, IGNORE_INDEX, IMAGE_TOKEN_ID, PAD_ID, SequenceLengths, VIDEO_TOKEN_ID, VISION_START_ID,
)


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
    assert packed.position_ids is None and "position_ids" not in packed.as_dict()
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


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
@pytest.mark.parametrize("pack_budget", [4096, 8192])
def test_long_pack_preserves_per_document_mrope_and_supervision(pack_budget):
    first, second = sample(2, 40), sample(4, 50)
    standalone = [collate_microbatch((item,), padding_length=2048, max_segment_length=2048,
                                    precompute_mrope=True) for item in (first, second)]
    packed = collate_microbatch((first, second), padding_length=pack_budget, max_segment_length=2048,
                                precompute_mrope=True)
    lengths = (first.lengths.physical, second.lengths.physical)
    total = sum(lengths)
    assert packed.input_ids.shape == (1, pack_budget)
    assert packed.segment_lengths[:2] == lengths and sum(packed.segment_lengths) == pack_budget
    assert max(packed.segment_lengths) <= 2048
    assert packed.padding_tokens == pack_budget - total
    for field in ("input_ids", "labels", "loss_mask"):
        actual = getattr(packed, field)
        assert torch.equal(actual[:, :lengths[0]], getattr(first, field))
        assert torch.equal(actual[:, lengths[0]:total], getattr(second, field))
    assert not packed.loss_mask[0, total:].any()
    assert torch.equal(packed.image_grid_thw, torch.cat([first.image_grid_thw, second.image_grid_thw]))
    assert torch.equal(packed.pixel_values, torch.cat([first.pixel_values, second.pixel_values]))
    assert torch.equal(packed.position_ids[..., :lengths[0]], standalone[0].position_ids[..., :lengths[0]])
    assert torch.equal(packed.position_ids[..., lengths[0]:total], standalone[1].position_ids[..., :lengths[1]])


@pytest.mark.parametrize("alignment", [1, 4])
def test_compact_padding_preserves_real_documents_and_physical_rows(alignment):
    docs = [sample(rows, 40 + index) for index, rows in enumerate((124, 126, 128, 130))]
    raw = tuple(doc.lengths.physical for doc in docs)
    widths = tuple(length + (-length % alignment) for length in raw)
    options = dict(padding_length=sum(widths) + 132, max_segment_length=128, pack_segment_alignment=alignment)
    baseline = collate_microbatch(docs, **options)
    packed = collate_microbatch(docs, compact_pack_padding=True, **options)

    assert packed.segment_lengths == (*widths, 64, 64, 4)
    assert baseline.segment_lengths[:len(docs)] == widths
    assert max(packed.segment_lengths) == max(baseline.segment_lengths)
    assert packed.logical_segment_lengths == ((*raw, 64, 64, 4) if alignment == 4 else ())
    assert packed.lengths == baseline.lengths and packed.padding_tokens == baseline.padding_tokens
    assert sum(packed.segment_lengths) == packed.input_ids.shape[-1] == options["padding_length"]
    for name, tensor in baseline.as_dict().items():
        assert torch.equal(packed.as_dict()[name], tensor)
    assert not packed.loss_mask[:, sum(widths):].any()


@pytest.mark.parametrize("tail,suffix", [(0, ()), (13, (7, 6)), (64, (16, 16, 16, 16))])
def test_compact_padding_respects_short_documents_and_legacy_shorter_splits(tail, suffix):
    docs = [sample(2, 40 + index) for index in range(4)]
    width = docs[0].lengths.physical
    packed = collate_microbatch(
        docs, padding_length=4 * width + tail, max_segment_length=128, compact_pack_padding=True,
    )
    assert packed.segment_lengths == (width,) * 4 + suffix


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
@pytest.mark.parametrize("image_rows,padding,compact", [
    ((2, 4), 5, False), ((4,), 0, False), ((124, 126, 128, 130), 132, True),
])
def test_qwen_cpu_mrope_matches_the_native_inputs(image_rows, padding, compact):
    from megatron.bridge.models.qwen.qwen3.modeling.rope import get_rope_index

    batches = tuple(sample(rows, 40 + index) for index, rows in enumerate(image_rows))
    physical = sum(batch.lengths.physical for batch in batches)
    packed = collate_microbatch(
        batches, padding_length=physical + padding, compact_pack_padding=compact,
        max_segment_length=max(batch.lengths.physical for batch in batches), precompute_mrope=True,
    )
    expected = [
        get_rope_index(2, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_START_ID, batch.input_ids,
                       image_grid_thw=batch.image_grid_thw)[0]
        for batch in batches
    ]
    expected.extend(torch.arange(width).view(1, 1, -1).expand(3, 1, -1)
                    for width in packed.segment_lengths[len(batches):])
    assert packed.position_ids is packed.as_dict()["position_ids"]
    assert packed.position_ids.device.type == "cpu"
    torch.testing.assert_close(packed.position_ids, torch.cat(expected, dim=-1), rtol=0, atol=0)


@pytest.mark.parametrize("size", [48, 16128])
def test_aligned_documents_keep_real_multimodal_rows_and_mask_all_slack(size):
    docs = [sample(rows, answer) for rows, answer in [(2, 40), (4, 50), (6, 60)]]
    pack = collate_microbatch(docs, padding_length=size, max_segment_length=2048, pack_segment_alignment=4)
    raw = tuple(d.lengths.physical for d in docs)
    assert raw == (7, 8, 9)
    assert pack.segment_lengths[:3] == (8, 8, 12)
    assert pack.logical_segment_lengths == (*raw, *pack.segment_lengths[3:])
    assert sum(pack.segment_lengths) == size
    assert all(0 < n <= 2048 and n % 4 == 0 for n in pack.segment_lengths)
    assert pack.padding_tokens == size - sum(raw) and pack.lengths.image == 6
    real_mask = torch.zeros(size, dtype=torch.bool)
    offset = 0
    for doc, n, width in zip(docs, raw, pack.segment_lengths[:3], strict=True):
        for field in ("input_ids", "labels", "loss_mask"):
            assert torch.equal(getattr(pack, field)[:, offset:offset+n], getattr(doc, field))
        real_mask[offset:offset+n] = True
        offset += width
    assert pack.input_ids[:, ~real_mask].eq(PAD_ID).all()
    assert pack.labels[:, ~real_mask].eq(0).all() and pack.loss_mask[:, ~real_mask].eq(0).all()
    assert torch.equal(pack.pixel_values, torch.cat([doc.pixel_values for doc in docs]))
    assert torch.equal(pack.image_grid_thw, torch.cat([doc.image_grid_thw for doc in docs]))
    assert pack.labels[pack.loss_mask.bool()].tolist() == [40, CHAT_END_ID, 50, CHAT_END_ID, 60, CHAT_END_ID]
    with pytest.raises(ValueError, match="exceeds"):
        collate_microbatch(docs, padding_length=24, max_segment_length=16, pack_segment_alignment=4)


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
@pytest.mark.parametrize("rows,budget", [((2, 4, 6), 48), ((6,), 12), ((4,), 8)])
def test_aligned_thd_offsets_and_per_document_mrope_match_native(rows, budget):
    from itertools import accumulate

    from megatron.bridge.models.qwen.qwen3.modeling.rope import get_rope_index
    from megatron.bridge.models.qwen.qwen3.modeling.model import _get_packed_seq_padding_mask
    from qwen_sft.megatron.packing import action58_packed_seq_params

    docs = [sample(n, 40+i) for i, n in enumerate(rows)]
    pack = collate_microbatch(docs, padding_length=budget, max_segment_length=16,
                              pack_segment_alignment=4, precompute_mrope=True)
    params = action58_packed_seq_params(pack.input_ids, pack.segment_lengths,
                                        logical_segment_lengths=pack.logical_segment_lengths)
    assert params.cu_seqlens_q.tolist() == [0, *accumulate(pack.logical_segment_lengths)]
    assert params.cu_seqlens_q_padded.tolist() == [0, *accumulate(pack.segment_lengths)]
    assert params.cu_seqlens_q is params.cu_seqlens_kv
    assert params.cu_seqlens_q_padded is params.cu_seqlens_kv_padded
    assert params.max_seqlen_q == max(pack.segment_lengths)
    assert params.seq_idx[0].tolist() == [i for i, n in enumerate(pack.segment_lengths) for _ in range(n)]
    mask = _get_packed_seq_padding_mask(params, total_tokens=budget, device=pack.input_ids.device)
    assert (mask is not None) == params.pad_between_seqs
    # Reconstruct the two mirrored THD lanes. Every physical row belongs to exactly one lane.
    lanes = [[], []]
    start = 0
    for i, n in enumerate(pack.segment_lengths):
        q = n // 4
        for lane in range(2):
            for part in (lane, 3 - lane):
                lanes[lane].extend(range(start + part*q, start + (part+1)*q))
        if i < len(docs):
            doc = docs[i]
            real = doc.lengths.physical
            expected, _ = get_rope_index(2, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_START_ID,
                                         doc.input_ids, image_grid_thw=doc.image_grid_thw)
            assert torch.equal(pack.position_ids[..., start:start+real], expected)
            if mask is not None:
                assert not mask[:, start:start+real].any()
                assert mask[:, start+real:start+n].all()
        start += n
    assert len(lanes[0]) == len(lanes[1]) == budget // 2
    assert sorted(lanes[0]+lanes[1]) == list(range(budget))
    assert sum(pack.loss_mask[:, lane].sum() for lane in lanes) == sum(doc.lengths.answer for doc in docs)
