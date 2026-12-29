import json
from pathlib import Path

import pytest

from tools.flash_next_expert_placement_probe import analyze, balance_experts, max_over_mean


def test_placement_is_equal_sized_deterministic_and_improves_skew():
    counts = [10, 10, 10, 10, 1, 1, 1, 1]
    groups = balance_experts(counts, 2)
    assert groups == balance_experts(counts, 2)
    assert [len(x) for x in groups] == [4, 4]
    assert max_over_mean(counts, groups) == 1
    assert max_over_mean(counts, [list(range(4)), list(range(4, 8))]) > 1.8
    with pytest.raises(ValueError):
        max_over_mean(counts, [[0, 1, 2, 3], [0, 5, 6, 7]])
    for value in ([1, -1], [1, True], []):
        with pytest.raises(ValueError):
            balance_experts(value, 2)


def test_analyzer_is_out_of_sample_and_fails_closed(tmp_path: Path):
    for rank in range(2):
        p = tmp_path / 'router_metrics' / f'dp_rank_{rank:05d}.jsonl'
        p.parent.mkdir(exist_ok=True)
        with p.open('w') as f:
            for step in (1, 2):
                counts = [10, 10, 1, 1]
                row = {'iteration': step, 'rank': rank, 'layers': [
                    {'layer': 'trunk.0', 'expert_counts': counts, 'tokens': 11, 'topk': 2,
                     'actual_assignments': sum(counts),
                     'expected_assignments': sum(counts), 'omitted_assignments': 0}]}
                f.write(json.dumps(row) + '\n')
    result = analyze([tmp_path], {1}, {2}, ep=2, num_experts=4)
    assert result['results'][0]['permuted_max_mean']['max'] == 1
    assert result['results'][0]['baseline_max_mean']['max'] > 1
    assert result['results'][0]['per_step'][0]['step'] == 2
    assert result['results'][0]['per_step'][0]['improved_layers'] == 1
    with pytest.raises(ValueError, match='disjoint'):
        analyze([tmp_path], {1}, {1}, ep=2, num_experts=4)
    with pytest.raises(ValueError, match='missing steps'):
        analyze([tmp_path], {1}, {3}, ep=2, num_experts=4)
