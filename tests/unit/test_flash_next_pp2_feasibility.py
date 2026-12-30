import pytest

from tools.flash_next_pp2_feasibility import candidate_groups, estimate


def test_pipeline_groups_are_node_local_for_ep_and_cross_node_for_pp():
    groups = candidate_groups()
    assert groups['expert_ep'] == [list(range(8)), list(range(8, 16))]
    assert groups['dense_dp'] == groups['expert_ep']
    assert groups['expert_edp'] == [[rank] for rank in range(16)]
    assert groups['pipeline'] == [[rank, rank + 8] for rank in range(8)]


def test_transport_includes_four_residual_streams_and_embedding():
    buckets = {name: {'elements': 800, 'bytes': 1600, 'tensors': 1}
               for name in ('stage0_expert', 'stage0_other', 'stage1_expert', 'stage1_other', 'frozen_engram')}
    result = estimate(buckets, physical_sequence=2048, hidden=2560, global_packs=64)
    assert result['ga_per_stage'] == 8
    assert result['hypothetical_boundary_bytes_per_rank_per_direction_per_microbatch'] == 52_428_800
    assert result['hypothetical_boundary_bytes_per_node_per_direction_per_update'] == 3_355_443_200
    assert result['ideal_balanced_two_stage_pipeline_fraction'] == pytest.approx(8 / 9)
    with pytest.raises(ValueError):
        estimate(buckets, global_packs=63)
