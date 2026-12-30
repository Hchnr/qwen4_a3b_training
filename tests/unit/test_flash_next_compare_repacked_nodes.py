from copy import deepcopy

import pytest

from tools.flash_next_compare_repacked_nodes import compare_node_multisets


def row(*samples, tokens=10):
    return {'samples': tuple(samples), 'nonpadding': tokens, 'supervised': 2, 'vision': 1}


def test_rank_reassignment_within_node_preserves_occurrence_multiset():
    base = {(0, 1): row(b'a', b'a'), (1, 1): row(b'b'),
            (2, 1): row(b'c'), (3, 1): row(b'd')}
    candidate = {(0, 1): row(b'b'), (1, 1): row(b'a', b'a'),
                 (2, 1): row(b'd'), (3, 1): row(b'c')}
    result = compare_node_multisets(base, candidate, world=4, node_size=2, first=1, last=1)
    assert result['status'] == 'PASS' and result['matched_node_steps'] == 2
    candidate[1, 1] = row(b'a')  # duplicate occurrences must not be silently discarded
    result = compare_node_multisets(base, candidate, world=4, node_size=2, first=1, last=1)
    assert result['status'] == 'DIFFERENT' and result['different_node_steps'] == 1


def test_cross_node_exchange_and_geometry_change_fail():
    base = {(rank, 1): row(bytes([rank])) for rank in range(4)}
    candidate = deepcopy(base)
    candidate[0, 1], candidate[2, 1] = candidate[2, 1], candidate[0, 1]
    result = compare_node_multisets(base, candidate, world=4, node_size=2, first=1, last=1)
    assert result['status'] == 'DIFFERENT' and result['different_node_steps'] == 2
    candidate = deepcopy(base)
    candidate[0, 1]['vision'] += 1
    assert compare_node_multisets(base, candidate, world=4, node_size=2, first=1, last=1)['status'] == 'DIFFERENT'
    del candidate[3, 1]
    with pytest.raises(ValueError, match='coverage'):
        compare_node_multisets(base, candidate, world=4, node_size=2, first=1, last=1)
    with pytest.raises(ValueError, match='topology'):
        compare_node_multisets(base, base, world=4, node_size=3, first=1, last=1)
