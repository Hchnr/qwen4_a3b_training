import json
from pathlib import Path
import pytest
from tools.flash_next_packing_trace_probe import greedy_packs, probe


def test_greedy_never_truncates_and_keeps_final_partial():
    assert greedy_packs([3, 4, 5, 2], 8) == [7, 7]
    assert greedy_packs([8, 1], 8) == [8, 1]
    for values, cap in (([9], 8), ([0], 8), ([True], 8), ([], 8), ([1], 0)):
        with pytest.raises(ValueError):
            greedy_packs(values, cap)


def test_probe_validates_samples_and_slot_coverage(tmp_path: Path):
    dest = tmp_path / 'trace/dp_rank_00000.jsonl'; dest.parent.mkdir()
    row = {'iteration': 1, 'global_id': 0, 'rank': 0, 'sequence_length': 7,
           'physical_sequence_length': 8, 'samples': [{'sequence_length': 3}, {'sequence_length': 4}]}
    dest.write_text(json.dumps(row) + '\n')
    x = probe([tmp_path], 1, 1, 1, 1, 12)['totals']
    assert x['tokens'] == 7 and x['old_fill_percent'] == 87.5 and x['new_packs'] == 1
    assert probe([tmp_path], 1, 1, 1, 1, 12, 5)['totals']['all_physical_segments_within_limit'] == 1
    assert probe([tmp_path], 1, 1, 1, 1, 12, 4)['totals']['all_physical_segments_within_limit'] == 0
    row['samples'][0]['sequence_length'] = 2; dest.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='sample lengths'):
        probe([tmp_path], 1, 1, 1, 1, 12)
    with pytest.raises(ValueError, match='missing or duplicate'):
        probe([tmp_path], 1, 2, 1, 1, 12)
