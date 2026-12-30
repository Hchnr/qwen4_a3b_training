"""Convert committed trace/router/audit records into explicit MFU geometry."""

from copy import deepcopy

import pytest

from qwen_sft.megatron.flash_next.mfu_trace import workload_from_step


def example():
    model = {'text_config': {'num_hidden_layers': 2, 'layer_types': ['linear_attention', 'full_attention'],
                             'num_experts': 4, 'num_experts_per_tok': 2,
                             'indexer_compress_ratio': 4, 'indexer_budget': 8, 'mtp_num_hidden_layers': 1},
             'vision_config': {'spatial_merge_size': 2}}
    traces, routers, audits = [], [], []
    for rank in range(2):
        batches = []
        for slot in range(2):
            samples = [{'sequence_length': n, 'grid': [[1, 2, 2]], 'vision_tokens': 1} for n in (3, 4)]
            traces.append({'rank': rank, 'iteration': 1, 'global_id': slot, 'sequence_length': 7,
                           'physical_sequence_length': 8, 'padding_tokens': 1, 'segment_lengths': [3, 4, 1],
                           'samples': samples, 'grid': [[1, 2, 2], [1, 2, 2]], 'vision_tokens': 2,
                           'optimizer_step': 1, 'vision_forwards': 2})
            trunk = dict(indexer_tokens=7, attention_pairs=16, candidate_block_pairs=1,
                         selected_block_pairs=1, teacher_token_pairs=4)
            mtp = dict(indexer_tokens=5, attention_pairs=9, candidate_block_pairs=0,
                       selected_block_pairs=0, teacher_token_pairs=0)
            batches.append({'global_id': slot, 'mtp_tokens': 5, 'lm_head_tokens': 7, 'mtp_head_tokens': 5,
                            'vision_forwards': 1, 'vision': {'grid': [[1, 2, 2], [1, 2, 2]],
                                                             'raw_patches': 8, 'merged_tokens': 2},
                            'qsa': {'trunk.1': trunk, 'mtp.0': mtp}})
        entries = []
        for layer, useful in [(1, 14), (2, 14), ('mtp.0', 10)]:
            entries.append({'layer': layer, 'tokens': 16, 'topk': 2, 'expert_counts': [8]*4,
                            'expected_assignments': 32, 'actual_assignments': 32, 'omitted_assignments': 0,
                            'useful_tokens': useful, 'useful_assignments': useful*2})
        routers.append({'rank': rank, 'iteration': 1, 'first_global_slot': 0, 'microbatches': 2, 'layers': entries})
        audits.append({'schema_version': 1, 'rank': rank, 'iteration': 1, 'microbatches': batches})
    return model, traces, routers, audits


def parse(model, traces, routers, audits):
    return workload_from_step(model, traces, routers, audits, iteration=1, world_size=2, gradient_accumulation=2)


def test_multirank_packed_step_uses_real_tokens_and_observed_qsa():
    model, traces, routers, audits = example()
    result = parse(model, traces, routers, audits)
    assert result['status'] == 'COMPLETE' and result['missing'] == []
    assert result['execution']['status'] == 'INCOMPLETE' and result['execution']['work'] is None
    assert result['summary']['nonpadding_tokens'] == 28
    assert result['summary']['physical_tokens'] == 32
    work = result['work']
    assert work['layers'][0] == {'tokens': 28, 'routed_assignments': 56}
    assert work['layers'][1] == {'tokens': 28, 'routed_assignments': 56, 'indexer_tokens': 28,
                                 'attention_pairs': 64, 'candidate_block_pairs': 4,
                                 'selected_block_pairs': 4, 'teacher_token_pairs': 16}
    assert work['mtp'] == {'tokens': 20, 'routed_assignments': 40, 'indexer_tokens': 20,
                           'attention_pairs': 36, 'candidate_block_pairs': 0,
                           'selected_block_pairs': 0, 'teacher_token_pairs': 0}
    assert work['vision'] == {'raw_patches': 32, 'attention_pairs': 128, 'merged_tokens': 8}
    assert (work['lm_head_tokens'], work['mtp_head_tokens']) == (28, 20)


def test_router_per_token_verification_requires_all_rank_layer_records():
    model, traces, routers, audits = example()
    assert not parse(model, traces, routers, audits)['summary']['router_output_per_token_topk_verified']
    for rank in routers:
        for layer in rank['layers']:
            layer['invalid_token_rows'] = 0
    assert parse(model, traces, routers, audits)['summary']['router_output_per_token_topk_verified']
    useful = routers[1]['layers'][0].pop('useful_tokens')
    assert not parse(model, traces, routers, audits)['summary']['router_output_per_token_topk_verified']
    routers[1]['layers'][0]['useful_tokens'] = useful
    del routers[1]['layers'][0]['invalid_token_rows']
    assert not parse(model, traces, routers, audits)['summary']['router_output_per_token_topk_verified']
    routers[1]['layers'][0]['invalid_token_rows'] = 1
    with pytest.raises(ValueError, match='invalid per-token output'):
        parse(model, traces, routers, audits)


def test_missing_physical_qsa_never_claims_executed_geometry():
    model, traces, routers, audits = example()
    for audit in audits:
        for microbatch in audit['microbatches']:
            microbatch['execution'] = {'mtp_tokens': 8, 'lm_head_tokens': 8,
                                       'mtp_head_tokens': 8, 'qsa': {}}
    result = parse(model, traces, routers, audits)
    assert result['status'] == 'COMPLETE'
    assert result['execution']['status'] == 'INCOMPLETE'
    assert result['execution']['work'] is None
    assert any('execution mtp.0' in item for item in result['execution']['missing'])


def test_single_4096_counts_real_sparse_work_and_mtp_tail():
    model, traces, routers, audits = example()
    model['text_config']['indexer_budget'] = 2048
    row = traces[0]
    row.update(sequence_length=4096, physical_sequence_length=4096, padding_tokens=0,
               segment_lengths=[4096], samples=[{'sequence_length': 4096, 'grid': [[1, 2, 2]], 'vision_tokens': 1}],
               grid=[[1, 2, 2]], vision_tokens=1, vision_forwards=1)
    router = routers[0]
    router.update(microbatches=1)
    for layer in router['layers']:
        useful = 4095 if layer['layer'] == 'mtp.0' else 4096
        layer.update(tokens=4096, expected_assignments=8192, actual_assignments=8192,
                     omitted_assignments=0, expert_counts=[2048]*4,
                     useful_tokens=useful, useful_assignments=2*useful)
    batch = audits[0]['microbatches'][0]
    batch.update(mtp_tokens=4095, lm_head_tokens=4096, mtp_head_tokens=4095,
                 vision={'grid': [[1, 2, 2]], 'raw_patches': 4, 'merged_tokens': 1},
                 qsa={'trunk.1': {'indexer_tokens': 4096, 'candidate_block_pairs': 2096128,
                                  'selected_block_pairs': 1572352, 'attention_pairs': 6295552,
                                  'teacher_token_pairs': 6295546},
                      'mtp.0': {'indexer_tokens': 4095, 'candidate_block_pairs': 2095104,
                                'selected_block_pairs': 1571840, 'attention_pairs': 6293504,
                                'teacher_token_pairs': 6293498}})
    audits[0]['microbatches'] = [batch]
    result = workload_from_step(model, [row], [router], [audits[0]], iteration=1, world_size=1,
                                gradient_accumulation=1)
    assert result['status'] == 'COMPLETE'
    assert result['work']['layers'][1]['attention_pairs'] == 6295552
    assert result['work']['mtp']['selected_block_pairs'] == 1571840
    assert result['work']['mtp']['tokens'] == 4095


@pytest.mark.parametrize('case', ['router_absent', 'legacy_router', 'audit_absent', 'audit_qsa_missing',
                                  'qsa_field_missing', 'missing_trace'])
def test_missing_evidence_is_incomplete_and_never_estimated(case):
    model, traces, routers, audits = example()
    if case == 'router_absent':
        routers.pop()
    elif case == 'legacy_router':
        for layer in routers[0]['layers']:
            del layer['useful_assignments']
            del layer['useful_tokens']
    elif case == 'audit_absent':
        audits.pop()
    elif case == 'audit_qsa_missing':
        del audits[0]['microbatches'][0]['qsa']['mtp.0']
    elif case == 'qsa_field_missing':
        del audits[0]['microbatches'][0]['qsa']['trunk.1']['teacher_token_pairs']
    else:
        traces.pop()
    result = parse(model, traces, routers, audits)
    assert result['status'] == 'INCOMPLETE' and result['missing'] and result['work'] is None


@pytest.mark.parametrize('case', ['rank_duplicate', 'bad_pad', 'missing_grid', 'wrong_image_tokens',
                                  'bad_router_counts', 'dropped', 'wrong_useful', 'bad_mtp',
                                  'fabricated_selection', 'duplicate_audit_slot', 'bad_schema', 'wrong_vision_execution'])
def test_inconsistent_evidence_is_rejected(case):
    model, traces, routers, audits = example()
    if case == 'rank_duplicate':
        routers.append(deepcopy(routers[0]))
    elif case == 'bad_pad':
        traces[0]['segment_lengths'] = [3, 4, 2]
    elif case == 'missing_grid':
        traces[0]['samples'][0]['grid'] = []
    elif case == 'wrong_image_tokens':
        traces[0]['samples'][0]['vision_tokens'] = 2
    elif case == 'bad_router_counts':
        routers[0]['layers'][1]['expert_counts'][0] -= 1
    elif case == 'dropped':
        routers[0]['layers'][0]['omitted_assignments'] = 1
    elif case == 'wrong_useful':
        routers[0]['layers'][2]['useful_assignments'] = 22
    elif case == 'bad_mtp':
        audits[0]['microbatches'][0]['mtp_tokens'] = 6
    elif case == 'fabricated_selection':
        audits[0]['microbatches'][0]['qsa']['trunk.1']['selected_block_pairs'] = 0
    elif case == 'duplicate_audit_slot':
        audits[0]['microbatches'].append(deepcopy(audits[0]['microbatches'][0]))
    elif case == 'wrong_vision_execution':
        audits[0]['microbatches'][0]['vision']['raw_patches'] = 9
    else:
        audits[0]['schema_version'] = 2
    with pytest.raises(ValueError):
        parse(model, traces, routers, audits)
