import json

import pytest

from tools.flash_next_compare_repacked_steps import SAMPLE_FIELDS, compare, read_window


def _sample(slot, length):
    data = {name: f'secret-{name}-{slot}' for name in SAMPLE_FIELDS}
    data.update(global_id=slot, source=0, epoch=0, position=slot, index=slot, worker=0, chunk=0,
                skips=[], grid=[[1, 2, 2]], sequence_length=length, supervised_tokens=1, vision_tokens=1)
    return data


def _row(slot, budget, samples):
    used = sum(sample['sequence_length'] for sample in samples)
    return {'rank': 0, 'iteration': 1, 'optimizer_step': 1, 'global_id': slot,
            'physical_sequence_length': budget, 'sequence_length': used, 'padding_tokens': budget - used,
            'supervised_tokens': sum(sample['supervised_tokens'] for sample in samples),
            'vision_tokens': sum(sample['vision_tokens'] for sample in samples),
            'segment_lengths': [*(sample['sequence_length'] for sample in samples), budget - used],
            'samples': samples}


def _write(directory, rows):
    directory.mkdir()
    (directory / 'dp_rank_00000.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


def test_repacking_matches_ordered_samples_not_only_token_counts(tmp_path):
    a, b = _sample(0, 3), _sample(1, 2)
    _write(tmp_path / 'base', [_row(0, 4, [a]), _row(1, 4, [b])])
    _write(tmp_path / 'same', [_row(0, 8, [a, b])])
    altered = dict(b, labels_hash='different-secret')
    _write(tmp_path / 'different', [_row(0, 8, [a, altered])])
    base = read_window(tmp_path / 'base', first=1, last=1, world=1, ga=2, budget=4)
    same = read_window(tmp_path / 'same', first=1, last=1, world=1, ga=1, budget=8)
    other = read_window(tmp_path / 'different', first=1, last=1, world=1, ga=1, budget=8)
    assert compare(base, same)['status'] == 'PASS'
    report = compare(base, other)
    assert report['status'] == 'DIFFERENT' and report['baseline_nonpadding_tokens'] == 5
    assert 'secret' not in json.dumps(report)


def test_missing_content_bad_segment_and_duplicate_slot_fail(tmp_path):
    sample = _sample(0, 3)
    del sample['pixels_hash']
    _write(tmp_path / 'missing', [_row(0, 4, [sample])])
    with pytest.raises(ValueError, match='per-sample'):
        read_window(tmp_path / 'missing', first=1, last=1, world=1, ga=1, budget=4)
    a, b = _sample(0, 3), _sample(1, 2)
    row = _row(0, 8, [a, b])
    row['segment_lengths'] = [4, 1, 3]
    _write(tmp_path / 'bad', [row])
    with pytest.raises(ValueError, match='geometry'):
        read_window(tmp_path / 'bad', first=1, last=1, world=1, ga=1, budget=8)
    _write(tmp_path / 'duplicate', [_row(0, 4, [a]), _row(0, 4, [b])])
    with pytest.raises(ValueError, match='repeated'):
        read_window(tmp_path / 'duplicate', first=1, last=1, world=1, ga=2, budget=4)
