"""Verify the standalone Flash-Next operation estimate from explicit geometry."""

from copy import deepcopy

import pytest

from qwen_sft.megatron.flash_next.mfu import estimate


def fixture():
    text = dict(num_hidden_layers=2, layer_types=['linear_attention', 'full_attention'],
                num_experts=2, num_experts_per_tok=2, hidden_size=2, hc_count=2,
                moe_intermediate_size=2, vocab_size=4,
                num_attention_heads=2, num_key_value_heads=1, head_dim=2, indexer_n_heads=1,
                indexer_kv_heads=1, indexer_head_dim=2,
                linear_key_head_dim=2, linear_num_key_heads=1, linear_conv_kernel_dim=4,
                linear_value_head_dim=2, linear_num_value_heads=1,
                ple_layer_ids=[1], mtp_num_hidden_layers=1)
    model = dict(text_config=text, vision_config=dict(depth=1, hidden_size=2, spatial_merge_size=2))
    weights = {}
    def put(prefix, names, shape=(2, 2)):
        for name in names:
            weights[prefix + name] = shape
    def add_layer(prefix, kind):
        moe = prefix + 'mlp.'
        put(moe, ('experts.gate_up_proj',), (2, 4, 2))
        put(moe, ('experts.down_proj',), (2, 2, 2))
        put(moe, ('gate.weight', 'shared_expert_gate.weight', 'shared_expert.gate_proj.weight',
                  'shared_expert.up_proj.weight', 'shared_expert.down_proj.weight'))
        for part in ('attn', 'mlp'):
            put(prefix + part + '_hyper_connection.',
                ('input_mix_weight_down.weight', 'input_mix_weight_up.weight', 'block_inject_weight.weight'))
        if kind == 'linear_attention':
            put(prefix + 'linear_attn.', ('in_proj_qkv.weight', 'in_proj_z.weight', 'in_proj_a.weight',
                                          'in_proj_b.weight', 'out_proj.weight'))
            put(prefix + 'linear_attn.', ('conv1d.weight',), (6, 1, 4))
        else:
            put(prefix + 'self_attn.', ('q_proj.weight',), (8, 2))
            put(prefix + 'self_attn.', ('k_proj.weight', 'v_proj.weight'), (2, 2))
            put(prefix + 'self_attn.', ('o_proj.weight',), (2, 4))
            put(prefix + 'self_attn.indexer.', ('index_qk_proj.weight',), (4, 2))
    for i, kind in enumerate(text['layer_types']):
        add_layer(f'model.language_model.layers.{i}.', kind)
    add_layer('mtp.layers.0.', 'full_attention')
    put('model.language_model.layers.0.ple.', ('key_proj.weight', 'value_proj.weight', 'conv1d.weight'))
    for p in ('model.language_model.hyper_connection_mixer.', 'mtp.hyper_connection_mixer.'):
        put(p, ('input_mix_weight_down.weight', 'input_mix_weight_up.weight'))
    put('mtp.', ('fc_embedding.weight', 'fc_hidden.weight'))
    put('', ('lm_head.weight',), (4, 2))
    put('model.visual.patch_embed.', ('proj.weight',), (2, 3, 1, 1, 1))
    put('model.visual.blocks.0.', ('attn.qkv.weight', 'attn.proj.weight', 'mlp.linear_fc1.weight', 'mlp.linear_fc2.weight'))
    put('model.visual.merger.', ('linear_fc1.weight', 'linear_fc2.weight'))
    qsa = dict(tokens=4, routed_assignments=8, attention_pairs=5, indexer_tokens=4,
               candidate_block_pairs=8, selected_block_pairs=3, teacher_token_pairs=4)
    mtp = dict(tokens=3, routed_assignments=6, attention_pairs=3, indexer_tokens=3,
               candidate_block_pairs=4, selected_block_pairs=2, teacher_token_pairs=2)
    work = dict(layers=[dict(tokens=4, routed_assignments=8), qsa], mtp=mtp,
                lm_head_tokens=4, mtp_head_tokens=3,
                vision=dict(raw_patches=4, attention_pairs=16, merged_tokens=1))
    return model, weights, work


def compute(model, weights, work, seconds=2, *, engram_trainable=True):
    return estimate(model, weights, work, world_size=16, peak_bf16_tflops=989.4, seconds=seconds,
                    engram_trainable=engram_trainable)


def test_dominant_components_and_global_mfu():
    model, weights, work = fixture()
    result = compute(model, weights, work)
    components = result['dominant_flops_by_component']
    assert components['qsa_attention'] == 12 * 4 * (5 + 3)
    assert components['qsa_indexer_scores'] == 2 * 2 * ((8 + 2*3) + (4 + 2*2))
    assert components['qsa_teacher_qk'] == 2 * 4 * (4 + 2)
    assert components['moe_routed'] == 6 * (8 + 4) * (8 + 8 + 6)
    assert components['vision_patch_projection'] == 4 * 4 * 6
    assert components['vision_attention'] == 12 * 2 * 16
    assert components['lm_head'] == 6 * 8 * 4
    assert components['mtp_lm_head'] == 6 * 8 * 3
    assert components['mtp_fusion'] == 6 * 3 * (4 + 2 * 4)
    assert result['dominant_flops'] == sum(components.values())
    assert result['estimated_mfu_percent'] == pytest.approx(100 * result['dominant_flops'] / (16 * 989.4e12 * 2))
    assert result['acceptance_ready'] is False


def test_independent_mtp_and_sparse_geometry_change_result():
    model, weights, work = fixture()
    base = compute(model, weights, work)
    edited = deepcopy(work)
    edited['layers'][1]['attention_pairs'] += 1
    changed = compute(model, weights, edited)
    assert changed['dominant_flops'] - base['dominant_flops'] == 12 * 4
    assert compute(model, weights, work, seconds=4)['estimated_mfu_percent'] == pytest.approx(base['estimated_mfu_percent'] / 2)


def test_frozen_table_removes_only_projection_input_gradients():
    model, weights, work = fixture()
    trainable = compute(model, weights, work, engram_trainable=True)
    frozen = compute(model, weights, work, engram_trainable=False)
    tokens = work['layers'][0]['tokens']
    # Two 2x2 projections omit one 2-FLOP-per-weight input-gradient matmul.
    expected_delta = 2 * tokens * (4 + 4)
    assert trainable['dominant_flops'] - frozen['dominant_flops'] == expected_delta
    assert trainable['dominant_flops_by_component']['ple'] - frozen['dominant_flops_by_component']['ple'] == expected_delta
    assert frozen['engram_trainable'] is False and frozen['acceptance_ready'] is False
    with pytest.raises(ValueError, match='must be a boolean'):
        compute(model, weights, work, engram_trainable=None)


@pytest.mark.parametrize('case', ['missing_weight', 'missing_route', 'dropped_route', 'missing_qsa',
                                  'bad_selected', 'mtp_overflow', 'bad_vision', 'zero_time',
                                  'wrong_expert_shape', 'wrong_head_shape', 'wrong_qsa_shape',
                                  'wrong_gdn_convolution', 'teacher_exceeds_attention'])
def test_missing_and_inconsistent_evidence_fails(case):
    model, weights, work = fixture()
    seconds = 2
    if case == 'missing_weight':
        del weights['mtp.fc_hidden.weight']
    elif case == 'missing_route':
        del work['layers'][0]['routed_assignments']
    elif case == 'dropped_route':
        work['layers'][0]['routed_assignments'] -= 1
    elif case == 'missing_qsa':
        del work['mtp']['teacher_token_pairs']
    elif case == 'bad_selected':
        work['mtp']['selected_block_pairs'] = 5
    elif case == 'mtp_overflow':
        work['mtp']['tokens'], work['mtp']['routed_assignments'] = 5, 10
    elif case == 'bad_vision':
        work['vision']['merged_tokens'] = 2
    elif case == 'wrong_expert_shape':
        weights['mtp.layers.0.mlp.experts.down_proj'] = (2, 2, 3)
    elif case == 'wrong_head_shape':
        weights['lm_head.weight'] = (5, 2)
    elif case == 'wrong_qsa_shape':
        weights['mtp.layers.0.self_attn.indexer.index_qk_proj.weight'] = (2, 2)
    elif case == 'wrong_gdn_convolution':
        weights['model.language_model.layers.0.linear_attn.conv1d.weight'] = (5, 1, 4)
    elif case == 'teacher_exceeds_attention':
        work['mtp']['teacher_token_pairs'] = 4
    else:
        seconds = 0
    with pytest.raises(ValueError):
        compute(model, weights, work, seconds)
