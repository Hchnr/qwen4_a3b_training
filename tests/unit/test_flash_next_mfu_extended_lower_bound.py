"""Conditional lower bound rejects missing execution or trainability evidence."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
sys.path.insert(0, str(TOOLS))
from flash_next_mfu_extended_lower_bound import conditional_extended_lower_bound
from test_flash_next_mfu_lower_bound import bundle as expert_bundle


DTYPES = {'forward_activation_dtype': 'bf16', 'forward_weight_dtype': 'bf16',
          'weight_grad_activation_dtype': 'bf16', 'weight_grad_output_grad_dtype': 'bf16'}


def bundle():
    data = expert_bundle()
    text = data['model']['text_config']
    text.update(layer_types=['linear_attention', 'full_attention'],
                shared_expert_intermediate_size=3,
                num_attention_heads=2, num_key_value_heads=1, head_dim=2,
                linear_num_key_heads=1, linear_key_head_dim=2,
                linear_num_value_heads=2, linear_value_head_dim=2,
                ple_layer_ids=[1], ple_embed_dim=8, hc_count=2, split_ngram_parts=2)
    data['window']['ep'] = 2
    data['source_manifest_sha256'] = 'a' * 64
    data['model_inventory_sha256'] = 'b' * 64
    shapes = data['shapes']
    native_shapes = {}

    def add(native, logical):
        native_shapes[native] = sum(a * b for _, (a, b) in logical)
        for name, shape in logical:
            shapes[name] = list(shape)

    for layer in range(2):
        hf = f'model.language_model.layers.{layer}.'
        native = f'language_model.decoder.layers.{layer}.'
        p, q = hf + 'mlp.shared_expert.', native + 'mlp.shared_experts.'
        add(q + 'linear_fc1.weight', [(p + 'gate_proj.weight', (3, 8)), (p + 'up_proj.weight', (3, 8))])
        add(q + 'linear_fc2.weight', [(p + 'down_proj.weight', (8, 3))])
        if layer == 0:
            p = hf + 'linear_attn.'
            add(native + 'self_attention.in_proj.weight', [(p + 'in_proj_qkv.weight', (8, 8)),
                (p + 'in_proj_z.weight', (4, 8)), (p + 'in_proj_a.weight', (2, 8)),
                (p + 'in_proj_b.weight', (2, 8))])
            add(native + 'self_attention.out_proj.weight', [(p + 'out_proj.weight', (8, 4))])
            p, q = hf + 'ple.', native + 'per_layer_embedding.'
            add(q + 'key_proj.weight', [(p + 'key_proj.weight', (16, 8))])
            add(q + 'value_proj.weight', [(p + 'value_proj.weight', (8, 8))])
            for index in range(2):
                shapes[p + f'ple_embedding.ngram_embedding.shard_{index}.weight'] = [16, 4]
        else:
            p = hf + 'self_attn.'
            add(native + 'self_attention.linear_qkv.weight', [(p + 'q_proj.weight', (8, 8)),
                (p + 'k_proj.weight', (2, 8)), (p + 'v_proj.weight', (2, 8))])
            add(native + 'self_attention.linear_proj.weight', [(p + 'o_proj.weight', (8, 4))])

    reports = []
    table = 'language_model.decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight'
    for rank in range(16):
        trainable = dict(native_shapes)
        for layer in range(2):
            p = f'language_model.decoder.layers.{layer}.mlp.experts.'
            for local in range(2):
                trainable[p + f'linear_fc1.weight{local}'] = 48
                trainable[p + f'linear_fc2.weight{local}'] = 24
        reports.append({'rank': rank, 'expert_parallel_rank': rank % 2,
                        'expert_global_ids': list(range(2 * (rank % 2), 2 * (rank % 2) + 2)),
                        'trainable': trainable, 'frozen': {table: 8},
                        'frozen_engram': {'name': table, 'shape': [2, 4],
                            'global_rows': [rank * 2, rank * 2 + 2], 'dtype': 'torch.bfloat16', 'device': 'cpu',
                            'optimizer_alias_found': False, 'host_optimizer_found': False}})
    data['parameter_reports'] = reports
    for step in data['steps']:
        observations = []
        for rank in range(16):
            matrices = [{'name': name, 'primary_forward_rows': 4, 'weight_grad_rows': 4, **DTYPES}
                        for name in native_shapes]
            experts = []
            for layer in range(2):
                op = {'primary_forward_rows': 8, 'weight_grad_rows': 8, **DTYPES}
                experts.append({'layer': layer, 'fc1': dict(op), 'fc2': dict(op)})
            observations.append({'rank': rank, 'iteration': step['iteration'],
                                 'source_manifest_sha256': 'a' * 64, 'operator_trace_sha256': 'c' * 64,
                                 'matrices': matrices, 'experts': experts})
        step['matrix_observations'] = observations
    return data


def test_exact_conditional_components_and_conservative_window():
    data = bundle()
    result = conditional_extended_lower_bound(data)
    factors = 50 * 16 * 3 * 4
    assert result['lower_bound_flops_by_component'] == {
        'routed_expert': 50 * 16 * 2 * 6 * 4 * 72,
        'shared_expert': factors * 144,
        'gdn_projection': factors * 160,
        'qsa_projection': factors * 128,
        'ple_projection': factors * 192,
    }
    assert result['lower_bound_flops'] == 8_755_200
    assert result['lower_bound_percent'] == pytest.approx(100 * 8_755_200 / (16 * 989.4e12 * 10))
    assert result['total_useful_token_rows'] == 50 * 16 * 3
    assert result['acceptance_ready'] is False
    assert 'LM/MTP head' in result['excluded']


def test_router_order_and_zero_owner_rows_do_not_change_bound():
    data = bundle()
    step = data['steps'][0]
    for router in step['routers']:
        router['layers'].reverse()
    for key in ('fc1', 'fc2'):
        for field in ('primary_forward_rows', 'weight_grad_rows'):
            step['matrix_observations'][0]['experts'][0][key][field] = 0
            step['matrix_observations'][1]['experts'][0][key][field] = 16
    assert conditional_extended_lower_bound(data)['lower_bound_flops'] == 8_755_200


@pytest.mark.parametrize('case', [
    'missing_report', 'duplicate_report', 'wrong_ep_owner', 'frozen_table_missing', 'frozen_table_alias',
    'frozen_table_trainable', 'frozen_table_overlap', 'frozen_source_shard_missing', 'frozen_table_dtype',
    'frozen_projection', 'wrong_native_size', 'expert_not_trainable', 'wrong_hf_shape',
    'observation_missing', 'duplicate_observation', 'wrong_step', 'wrong_source', 'invalid_profile_sha',
    'matrix_missing', 'matrix_duplicate', 'matrix_extra', 'wrong_forward_rows', 'wrong_wgrad_rows',
    'unknown_weight_dtype', 'unknown_wgrad_dtype', 'missing_physical', 'expert_missing',
    'expert_duplicate_layer', 'expert_total_mismatch', 'expert_backward_mismatch', 'short_window',
])
def test_uncertain_or_contradictory_evidence_fails_closed(case):
    data = bundle()
    reports, step = data['parameter_reports'], data['steps'][0]
    row = step['matrix_observations'][0]
    if case == 'missing_report':
        reports.pop()
    elif case == 'duplicate_report':
        reports[-1] = deepcopy(reports[0])
    elif case == 'wrong_ep_owner':
        reports[0]['expert_global_ids'] = [2, 3]
    elif case == 'frozen_table_missing':
        reports[0].pop('frozen_engram')
    elif case == 'frozen_table_alias':
        reports[0]['frozen_engram']['optimizer_alias_found'] = True
    elif case == 'frozen_table_trainable':
        table = reports[0]['frozen_engram']['name']
        reports[0]['trainable'][table] = reports[0]['frozen'][table]
    elif case == 'frozen_table_overlap':
        reports[0]['frozen_engram']['global_rows'] = [2, 4]
    elif case == 'frozen_source_shard_missing':
        data['shapes'].pop('model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight')
    elif case == 'frozen_table_dtype':
        reports[0]['frozen_engram']['dtype'] = 'torch.float32'
    elif case == 'frozen_projection':
        name = row['matrices'][0]['name']
        reports[0]['frozen'][name] = reports[0]['trainable'][name]
    elif case == 'wrong_native_size':
        reports[0]['trainable'][row['matrices'][0]['name']] += 1
    elif case == 'expert_not_trainable':
        reports[0]['trainable'].pop('language_model.decoder.layers.0.mlp.experts.linear_fc1.weight0')
    elif case == 'wrong_hf_shape':
        data['shapes']['model.language_model.layers.1.self_attn.q_proj.weight'][0] += 1
    elif case == 'observation_missing':
        step['matrix_observations'].pop()
    elif case == 'duplicate_observation':
        step['matrix_observations'][-1] = deepcopy(row)
    elif case == 'wrong_step':
        row['iteration'] += 1
    elif case == 'wrong_source':
        row['source_manifest_sha256'] = 'd' * 64
    elif case == 'invalid_profile_sha':
        row['operator_trace_sha256'] = 'missing'
    elif case == 'matrix_missing':
        row['matrices'].pop()
    elif case == 'matrix_duplicate':
        row['matrices'].append(deepcopy(row['matrices'][0]))
    elif case == 'matrix_extra':
        row['matrices'][0]['name'] = 'unknown'
    elif case == 'wrong_forward_rows':
        row['matrices'][0]['primary_forward_rows'] = 3
    elif case == 'wrong_wgrad_rows':
        row['matrices'][0]['weight_grad_rows'] = 3
    elif case == 'unknown_weight_dtype':
        row['matrices'][0]['forward_weight_dtype'] = 'fp8'
    elif case == 'unknown_wgrad_dtype':
        row['matrices'][0].pop('weight_grad_activation_dtype')
    elif case == 'missing_physical':
        step['traces'][0].pop('physical_sequence_length')
    elif case == 'expert_missing':
        row['experts'].pop()
    elif case == 'expert_duplicate_layer':
        row['experts'][1]['layer'] = 0
    elif case == 'expert_total_mismatch':
        row['experts'][0]['fc1']['primary_forward_rows'] += 1
        row['experts'][0]['fc1']['weight_grad_rows'] += 1
    elif case == 'expert_backward_mismatch':
        row['experts'][0]['fc1']['weight_grad_rows'] -= 1
    else:
        data['window']['last_iteration'] -= 1
        data['steps'].pop()
    with pytest.raises((ValueError, KeyError)):
        conditional_extended_lower_bound(data)
