import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from summarize_full_model_baseline import summarize


def _result():
    rows = [dict(stage='step-001-grad', name='a', compared_elements=10, violations=2, nonfinite=0,
                 max_absolute_difference=1.0, relative_l2=0.25),
            dict(stage='step-001-grad', name='b', compared_elements=30, violations=3, nonfinite=0,
                 max_absolute_difference=3.0, relative_l2=None),
            dict(stage='step-001-optimizer', name='a::master_param', compared_elements=10, violations=0,
                 nonfinite=0, max_absolute_difference=0.0, relative_l2=0.0)]
    return dict(status='MISMATCH', atol=0, rtol=0, steps=1, world_size=8, tensors=rows,
                run_configs=dict(status='PASS', comparison='repeat'),
                traces=dict(atol=0, rtol=0, values=[dict(field='loss', absolute_difference=0.1)]))


def test_descriptive_statistics_are_across_tensors_and_not_a_pass():
    result = summarize(_result())
    assert result['kind'] == 'descriptive_baseline_only' and result['equivalence_decision'] is None
    assert result['original_zero_tolerance_status'] == 'MISMATCH'
    group = result['tensor_groups']['step-001-grad/grad']
    assert group['elements'] == 40 and group['nonzero_element_differences'] == 5
    assert group['fraction_nonzero'] == 0.125
    assert group['tensor_max_abs_percentiles']['p50'] == 2.0
    assert group['tensor_relative_l2_undefined'] == 1
    assert len(result['per_tensor']) == 3


def test_only_zero_tolerance_repeats_can_be_described_as_baseline():
    for field in ('atol', 'rtol'):
        result = _result(); result[field] = 1
        with pytest.raises(ValueError, match='zero tolerances'):
            summarize(result)
    result = _result(); result['run_configs']['comparison'] = 'mixed'
    with pytest.raises(ValueError, match='repeat provenance'):
        summarize(result)
    result = _result(); result['traces']['atol'] = 1
    with pytest.raises(ValueError, match='zero tolerances'):
        summarize(result)


def test_duplicate_or_impossible_statistics_are_rejected():
    result = _result(); result['tensors'].append(result['tensors'][0])
    with pytest.raises(ValueError, match='Duplicate'):
        summarize(result)
    result = _result(); result['tensors'][0]['violations'] = 11
    with pytest.raises(ValueError, match='Invalid tensor'):
        summarize(result)
