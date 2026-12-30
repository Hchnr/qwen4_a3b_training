from types import SimpleNamespace

import pytest
import torch

from qwen_sft.data.loader import Fetched
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths
from tools.flash_next_stage4_real_data_audit import (REQUIRED_SAMPLE_TRACE, check_occurrence, check_pack,
                                                     check_source_pack, merge_sixk_plan)


def _batch(ids, labels, mask, image):
    return TokenBatch(torch.tensor([ids]), torch.tensor([labels]), torch.tensor([mask]),
                      torch.tensor([[image]], dtype=torch.float32), torch.tensor([[1, 1, 1]]),
                      SequenceLengths(1, sum(mask), 1, len(ids)))


def test_pack_preserves_document_order_and_images():
    first = _batch([1, 2, 3], [4, 5, 6], [0, 1, 1], 7)
    second = _batch([8, 9], [10, 11], [0, 1], 12)
    result = check_pack([first, second], 8, precompute_mrope=False)
    assert result.input_ids[0, :5].tolist() == [1, 2, 3, 8, 9]
    assert result.loss_mask[0, :5].tolist() == [0, 1, 1, 0, 1]
    assert result.segment_lengths[:2] == (3, 2)
    assert result.pixel_values.flatten().tolist() == [7, 12]
    assert result.padding_tokens == 3


def test_pack_rejects_missing_visual_input():
    batch = _batch([1, 2], [3, 4], [0, 1], 5)
    batch = TokenBatch(batch.input_ids, batch.labels, batch.loss_mask,
                       torch.empty((0, 1)), batch.image_grid_thw, batch.lengths)
    with pytest.raises(ValueError, match='missing image'):
        check_pack([batch], 4, precompute_mrope=False)


def test_occurrence_checks_original_stream_and_real_content():
    batch = _batch([1, 2], [3, 4], [0, 1], 5)
    trace = {key: 0 for key in REQUIRED_SAMPLE_TRACE}
    trace.update(sequence_length=2, grid=[[1, 1, 1]])
    item = Fetched(batch, 'private', 0, trace, 2)
    loader = SimpleNamespace(_workers=(1,), schedule=SimpleNamespace(seed=42, source_at=lambda _: 0),
                             fetch=lambda _: item)
    sharder = SimpleNamespace(index_at=lambda epoch, stream, position: 7 if stream == 2 else 8)
    sample = {'rank': 2, 'global_id': 9, 'source': 0, 'worker': 0, 'epoch': 0,
              'position': 0, 'index': 7, 'chunk': 0, 'skips': [], 'key': 'private',
              **trace}
    occurrence = {'origin_rank': 2, 'sample': sample}
    assert check_occurrence(occurrence, loader, {0: sharder}) is item
    with pytest.raises(ValueError, match='stream'):
        check_occurrence({'origin_rank': 3, 'sample': {**sample, 'rank': 3}}, loader, {0: sharder})
    with pytest.raises(ValueError, match='content'):
        check_occurrence({'origin_rank': 2, 'sample': {**sample, 'sequence_length': 3}}, loader, {0: sharder})
    incomplete = Fetched(batch, 'private', 0, {'sequence_length': 2}, 2)
    with pytest.raises(ValueError, match='content'):
        check_occurrence(occurrence, SimpleNamespace(**{**vars(loader), 'fetch': lambda _: incomplete}), {0: sharder})


def test_original_pack_rejects_changed_collated_content():
    expected = {k: 0 for k in ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash', 'grid',
                               'segment_lengths', 'sequence_length', 'physical_sequence_length',
                               'padding_tokens', 'supervised_tokens', 'vision_tokens', 'source',
                               'index', 'epoch', 'position', 'chunk')}
    expected['samples'] = [{k: 0 for k in ('source', 'index', 'epoch', 'position', 'chunk')}]
    loader = SimpleNamespace(collate=lambda _: (None, {**expected, 'input_ids_hash': 1}))
    with pytest.raises(ValueError, match='pack content'):
        check_source_pack(expected, [object()], loader)


def test_sixk_plan_keeps_c_order_and_rejects_capacity_overflow():
    def item(length, vision, label):
        return {'sample': {'sequence_length': length, 'vision_tokens': vision}, 'label': label}
    first, second, third = item(1000, 256, 'a'), item(1200, 256, 'b'), item(1400, 512, 'c')
    assert [x['label'] for x in merge_sixk_plan({'packs': [[first, second], [third]]})] == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='document cap'):
        merge_sixk_plan({'packs': [[first] * 5, [second] * 4]})
    with pytest.raises(ValueError, match='capacity'):
        merge_sixk_plan({'packs': [[item(2048, 1000, 'a')], [item(2048, 1000, 'b')]]})
    with pytest.raises(ValueError, match='two nonempty'):
        merge_sixk_plan({'packs': [[first], []]})
