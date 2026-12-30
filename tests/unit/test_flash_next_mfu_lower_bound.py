"""Conservative routed expert bound must reject gaps and invalid evidence."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

spec = spec_from_file_location('flash_next_mfu_lower_bound',
    Path(__file__).resolve().parents[2] / 'tools/flash_next_mfu_lower_bound.py')
module = module_from_spec(spec)
spec.loader.exec_module(module)


def bundle():
    text = {'num_hidden_layers': 2, 'num_experts': 4, 'num_experts_per_tok': 2,
            'hidden_size': 8, 'moe_intermediate_size': 3}
    shapes = {}
    for i in range(2):
        p = f'model.language_model.layers.{i}.mlp.experts.'
        shapes[p + 'gate_up_proj'] = [4, 6, 8]
        shapes[p + 'down_proj'] = [4, 8, 3]
    steps = []
    for iteration in range(5, 55):
        traces, routers = [], []
        for rank in range(16):
            traces.append({'rank': rank, 'global_id': iteration - 1, 'iteration': iteration,
                           'optimizer_step': iteration, 'sequence_length': 3,
                           'physical_sequence_length': 4, 'padding_tokens': 1})
            layers = []
            for i in range(2):
                layers.append({'layer': f'trunk.{i}', 'tokens': 4, 'topk': 2,
                               'useful_tokens': 3, 'useful_assignments': 6,
                               'expected_assignments': 8, 'actual_assignments': 8,
                               'expert_counts': [2, 2, 2, 2], 'omitted_assignments': 0})
            routers.append({'rank': rank, 'iteration': iteration, 'first_global_slot': iteration - 1,
                            'microbatches': 1, 'layers': layers})
        steps.append({'iteration': iteration, 'traces': traces, 'routers': routers})
    return {'model': {'text_config': text}, 'shapes': shapes, 'steps': steps,
            'window': {'world_size': 16, 'gradient_accumulation': 1, 'dtype': 'bf16',
                       'tp': 1, 'pp': 1, 'cp': 1, 'data_parallel_size': 16,
                       'first_iteration': 5, 'last_iteration': 54,
                       'coordinator_start_ns': 1_000_000_000, 'coordinator_end_ns': 11_000_000_000,
                       'timing_scope': 'coordinator_monotonic_encloses_all_ranks_and_updates',
                       'dense_bf16_peak_tflops_per_gpu': 989.4}}


def test_experts_only_formula_with_padding_and_world_window():
    data = bundle()
    result = module.conditional_lower_bound(data)
    # 50 updates * 16 ranks * 2 layers * (3 useful tokens * 2 routes).
    assignments = 50 * 16 * 2 * 3 * 2
    # Four FLOPs per weight: forward and weight gradient each cost two.
    expected_flops = assignments * 4 * (3 * 8 * 3)
    assert result['total_useful_assignments'] == assignments
    assert result['lower_bound_flops'] == expected_flops
    assert result['lower_bound_percent'] == pytest.approx(100 * expected_flops / (16 * 989.4e12 * 10))
    assert result['acceptance_ready'] is False
    assert 'input gradients' in result['excluded']
    data['window']['coordinator_end_ns'] += 10_000_000_000
    assert module.conditional_lower_bound(data)['lower_bound_percent'] == pytest.approx(result['lower_bound_percent'] / 2)


@pytest.mark.parametrize('mutation', ['short_window', 'rank_missing', 'duplicate_rank', 'step_gap', 'route_drop',
                                       'useful_padding', 'expert_shape', 'unsynced_timing', 'bool_topology',
                                       'bool_route', 'replicated_dp', 'non_bf16', 'nonfinite_peak'])
def test_incomplete_or_inconsistent_evidence_rejected(mutation):
    data = bundle()
    w, step = data['window'], data['steps'][0]
    if mutation == 'short_window':
        w['last_iteration'] -= 1
        data['steps'].pop()
    elif mutation == 'rank_missing':
        step['routers'].pop()
    elif mutation == 'duplicate_rank':
        step['routers'][-1] = deepcopy(step['routers'][0])
    elif mutation == 'step_gap':
        data['steps'][1]['iteration'] += 1
    elif mutation == 'route_drop':
        step['routers'][0]['layers'][0]['actual_assignments'] -= 1
    elif mutation == 'useful_padding':
        step['routers'][0]['layers'][0]['useful_tokens'] = 4
    elif mutation == 'expert_shape':
        data['shapes']['model.language_model.layers.0.mlp.experts.down_proj'][2] += 1
    elif mutation == 'unsynced_timing':
        w['timing_scope'] = 'maximum_of_independent_rank_durations'
    elif mutation == 'bool_topology':
        w['tp'] = True
    elif mutation == 'bool_route':
        step['routers'][0]['layers'][0]['omitted_assignments'] = False
    elif mutation == 'replicated_dp':
        w['data_parallel_size'] = 8
    elif mutation == 'non_bf16':
        w['dtype'] = 'fp8'
    else:
        w['dense_bf16_peak_tflops_per_gpu'] = float('nan')
    with pytest.raises(ValueError):
        module.conditional_lower_bound(data)
