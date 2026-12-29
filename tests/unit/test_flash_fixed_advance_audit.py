from types import SimpleNamespace

import pytest
import torch

from tools.flash_fixed_advance.audit_data import check_pack, check_sample_metadata, digest


def test_selected_chunk_and_skip_metadata_validation():
    check_sample_metadata({'chunk': 2, 'requested_rows': [4, 5], 'skips': []}, 2)
    for sample, error in [
        ({'chunk': 2, 'requested_rows': [4, 5], 'skips': [{'reason': 'missing_media'}]}, 'skipped'),
        ({'chunk': 2, 'requested_rows': [4, 4], 'skips': []}, 'requested rows'),
        ({'chunk': -1, 'requested_rows': [-2, -1], 'skips': []}, 'identity'),
        ({'chunk': 0, 'requested_rows': [0, 1]}, 'skipped'),
    ]:
        with pytest.raises(ValueError, match=error):
            check_sample_metadata(sample, 2)


def test_pack_audit_detects_changed_tokens_and_image_patches():
    ids = torch.tensor([[10, 11, 12, 20, 21, 22, 0, 0]])
    labels = torch.tensor([[-100, 11, 12, -100, 21, 22, -100, -100]])
    mask = torch.tensor([[0, 1, 1, 0, 1, 1, 0, 0]])
    pixels = torch.arange(16).reshape(8, 2)
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]])
    batch = SimpleNamespace(input_ids=ids, labels=labels, loss_mask=mask, pixel_values=pixels,
                            image_grid_thw=grid, segment_lengths=(3, 3, 2),
                            lengths=SimpleNamespace(physical=6), padding_tokens=2)
    records = []
    for index in range(2):
        span = slice(index * 3, (index + 1) * 3)
        records.append({'key': str(index), 'chunk': index, 'requested_rows': [index * 2, index * 2 + 1],
                        'skips': [], 'sequence_length': 3, 'grid': [[1, 2, 2]],
                        'input_ids_hash': digest(ids[:, span]), 'labels_hash': digest(labels[:, span]),
                        'mask_hash': digest(mask[:, span]),
                        'pixels_hash': digest(pixels[index * 4:(index + 1) * 4])})
    samples = tuple(SimpleNamespace(to_record=lambda record=record: record) for record in records)
    delivered = SimpleNamespace(samples=samples)
    audit = check_pack(batch, delivered, 8, 2)
    assert audit['valid_tokens'] == 6 and audit['ce'] == 4 and audit['mtp'] == 4
    batch.input_ids[0, 0] += 1
    with pytest.raises(ValueError, match='packed input_ids differs'):
        check_pack(batch, delivered, 8, 2)
    batch.input_ids[0, 0] -= 1
    batch.pixel_values[0, 0] += 1
    with pytest.raises(ValueError, match='image patches differ'):
        check_pack(batch, delivered, 8, 2)
