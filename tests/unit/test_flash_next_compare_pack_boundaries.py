import pytest

from tools.flash_next_compare_pack_boundaries import _pack_endpoints, compare


def test_pack_update_intervals_and_tail():
    assert _pack_endpoints([6, 4, 6, 4, 8], 10) == [2, 4, 5]
    result = compare([[6, 4, 6, 4, 8]], 10, 20, 2)
    assert result['small_complete_updates'] == 1
    assert result['big_packs_including_tail'] == 2
    assert result['paired_update_positions'] == 1
    assert result['same_sample_interval'] == 1


def test_equal_physical_work_does_not_imply_same_samples():
    result = compare([[7, 7, 2, 2, 7, 7]], 10, 20, 2)
    assert result['different_sample_interval'] > 0
    for args in (([[2]], 3, 5, 2), ([[4]], 3, 6, 2), ([[]], 3, 6, 2)):
        with pytest.raises(ValueError):
            compare(*args)
