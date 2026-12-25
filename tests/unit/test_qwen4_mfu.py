import pytest

from qwen_sft.megatron.mfu import _component_flops, _step_geometry


def test_qwen4_flops_exclude_padding_and_keep_sample_and_frame_boundaries():
    samples = [
        {"sequence_length": 4, "vision_tokens": 2, "grid": [[2, 2, 2]]},
        {"sequence_length": 7, "vision_tokens": 2, "grid": [[1, 2, 4]]},
    ]
    row = {"iteration": 5, "sequence_length": 11, "samples": samples}
    padded = dict(row, physical_sequence_length=16, segment_lengths=[4, 7, 5])
    geometry = _step_geometry([padded], dense_limit=10, merge_unit=4)[5]
    assert geometry == {
        "language_positions": 11, "language_causal_pairs": 38,
        "vision_raw_patches": 16, "vision_noncausal_pairs": 96, "vision_merged_tokens": 4,
    }
    assert _step_geometry([row | {"segment_lengths": [4, 7]}], dense_limit=10, merge_unit=4)[5] == geometry

    coefficients = {"qsa_core": 2, "gdn": 3, "vision_patch_linears": 5, "vision_core": 7, "vision_merger": 11}
    assert _component_flops(coefficients, geometry) == {
        "qsa_core": 76, "gdn": 33, "vision_patch_linears": 80, "vision_core": 672, "vision_merger": 44,
    }


def test_qwen4_dense_estimator_rejects_long_qsa_segments():
    row = {
        "iteration": 5, "sequence_length": 8, "vision_tokens": 1, "grid": [[1, 2, 2]],
        "physical_sequence_length": 12, "segment_lengths": [12],
    }
    with pytest.raises(ValueError, match="Sparse QSA padding"):
        _step_geometry([row], dense_limit=10, merge_unit=4)
    with pytest.raises(ValueError, match="Sparse QSA documents"):
        _step_geometry([dict(row, sequence_length=11)], dense_limit=10, merge_unit=4)


def test_text_only_compact_head_counts_only_supervised_rows():
    row = dict(iteration=1, sequence_length=8, supervised_tokens=3, grid=[], vision_tokens=0)
    geometry = _step_geometry([row], 10, 4, supervised_output=True)[1]
    coefficients = {"lm_head": 10, "gdn": 2, "vision_core": 5}
    assert _component_flops(coefficients, geometry) == {"lm_head": 30, "gdn": 16, "vision_core": 0}
    full = _step_geometry([row], 10, 4)[1]
    assert _component_flops(coefficients, full)["lm_head"] == 80
