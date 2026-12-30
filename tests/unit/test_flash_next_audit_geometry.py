"""Workload audit records require observed per-operation tensors."""

import pytest
import torch

from qwen_sft.megatron.flash_next.audit_geometry import (
    MicrobatchGeometry, MissingGeometryObservation, StepGeometry,
)
from qwen_sft.megatron.flash_next.mfu_trace import workload_from_step


def tensor(values):
    return torch.tensor(values, dtype=torch.int64)


def fill_batch(slot, *, drop=False):
    batch = MicrobatchGeometry(slot, real_lengths=[3, 4], physical_length=8,
                               layer_types=['linear_attention', 'full_attention'],
                               num_experts=4, topk=2, block_size=4, budget_blocks=2,
                               spatial_merge_size=2)
    main = [0, 1, 2, 3, 4, 5, 6]
    mtp = [0, 1, 3, 4, 5]
    mtp_mask = torch.zeros(8, dtype=torch.bool)
    mtp_mask[mtp] = True
    real_mask = torch.zeros(8, dtype=torch.bool)
    real_mask[main] = True
    batch.observe_mtp(mtp_mask)
    batch.observe_mtp_forward(torch.arange(8))
    batch.observe_vision(tensor([[1, 2, 2], [1, 2, 2]]), torch.zeros(8, 3), torch.zeros(2, 2))
    batch.observe_head('lm_head', torch.arange(8))
    batch.observe_head('mtp_head', torch.arange(8))
    routes = tensor([[0, 1]] * 8)
    if drop:
        routes[0, 1] = -1
    for layer in ('trunk.0', 'trunk.1', 'mtp.0'):
        batch.observe_router(layer, routes, mtp_mask if layer == 'mtp.0' else real_mask)
    batch.observe_indexer_projection('trunk.1', tensor(main))
    batch.observe_indexer_projection('mtp.0', tensor(mtp))
    batch.observe_selection('trunk.1', tensor([6]), torch.tensor([[True]]), torch.tensor([[True]]))
    batch.observe_selection('mtp.0', tensor([]), torch.empty((0, 0), dtype=torch.bool),
                            torch.empty((0, 0), dtype=torch.bool))
    attention = torch.zeros((7, 4), dtype=torch.bool)
    for i, length in enumerate([1, 2, 3, 1, 2, 3, 4]):
        attention[i, :length] = True
    positions = torch.arange(4).repeat(7, 1)
    batch.observe_attention('trunk.1', tensor(main), positions, attention)
    batch.observe_attention('mtp.0', tensor(mtp), positions[[0, 1, 3, 4, 5]], attention[[0, 1, 3, 4, 5]])
    batch.observe_attention('trunk.1', tensor([6]), torch.arange(4).unsqueeze(0),
                            torch.ones((1, 4), dtype=torch.bool), teacher=True)
    batch.observe_attention('mtp.0', tensor([]), torch.empty((0, 0), dtype=torch.int64),
                            torch.empty((0, 0), dtype=torch.bool), teacher=True)
    executed_attention = torch.zeros((8, 4), dtype=torch.bool)
    executed_attention[:7] = attention
    executed_attention[7, 0] = True
    candidate = torch.zeros((8, 1), dtype=torch.bool)
    candidate[6, 0] = True
    teacher = torch.zeros((8, 4), dtype=torch.bool)
    teacher[6] = True
    for layer in ('trunk.1', 'mtp.0'):
        batch.observe_executed_indexer_projection(layer, torch.arange(8))
        batch.observe_executed_qsa(layer, torch.arange(8), candidate, candidate,
                                   executed_attention, teacher if layer == 'trunk.1' else torch.zeros_like(teacher))
    return batch


def test_observed_events_emit_compatible_rank_step_and_no_padding_work():
    step = StepGeometry(rank=0, iteration=1, gradient_accumulation=2)
    for slot in (0, 1):
        step.add(fill_batch(slot))
    audit, router = step.finish()
    assert audit['microbatches'][0]['qsa']['trunk.1'] == {
        'indexer_tokens': 7, 'attention_pairs': 16, 'candidate_block_pairs': 1,
        'selected_block_pairs': 1, 'teacher_token_pairs': 4,
    }
    assert audit['microbatches'][0]['qsa']['mtp.0'] == {
        'indexer_tokens': 5, 'attention_pairs': 9, 'candidate_block_pairs': 0,
        'selected_block_pairs': 0, 'teacher_token_pairs': 0,
    }
    assert router['layers'][0]['expert_counts'] == [16, 16, 0, 0]
    assert router['layers'][2]['useful_assignments'] == 20
    model = {'text_config': {'num_hidden_layers': 2, 'layer_types': ['linear_attention', 'full_attention'],
                             'num_experts': 4, 'num_experts_per_tok': 2, 'indexer_compress_ratio': 4,
                             'indexer_budget': 8, 'mtp_num_hidden_layers': 1},
             'vision_config': {'spatial_merge_size': 2}}
    traces = []
    for slot in (0, 1):
        traces.append({'rank': 0, 'iteration': 1, 'global_id': slot, 'sequence_length': 7,
                       'physical_sequence_length': 8, 'padding_tokens': 1, 'segment_lengths': [3, 4, 1],
                       'samples': [{'sequence_length': n, 'grid': [[1, 2, 2]], 'vision_tokens': 1}
                                   for n in (3, 4)],
                       'grid': [[1, 2, 2], [1, 2, 2]], 'vision_tokens': 2, 'optimizer_step': 1,
                       'vision_forwards': 2})
    result = workload_from_step(model, traces, [router], [audit], iteration=1, world_size=1,
                                gradient_accumulation=2)
    assert result['status'] == 'COMPLETE'
    assert result['work']['layers'][1]['attention_pairs'] == 32
    assert result['work']['mtp']['tokens'] == 10
    assert result['execution']['status'] == 'COMPLETE'
    physical = result['execution']['work']
    assert physical['mtp']['tokens'] == 16 and physical['mtp']['routed_assignments'] == 32
    assert physical['mtp']['attention_pairs'] == 34
    assert physical['mtp']['candidate_score_cells'] == 16
    assert physical['mtp_head_tokens'] == 16
    assert result['work']['mtp_head_tokens'] == 10


def test_missing_operations_or_duplicate_rows_fail_closed():
    batch = fill_batch(0)
    del batch._qsa['trunk.1']['teacher'][6]
    with pytest.raises(MissingGeometryObservation, match='trunk.1 teacher'):
        batch.finish()
    other = fill_batch(0)
    with pytest.raises(ValueError, match='duplicate'):
        other.observe_attention('trunk.1', tensor([0]), tensor([0]).unsqueeze(0), torch.tensor([[True]]))
    # Backward recomputation does not count as a second logical forward.
    other.observe_attention('trunk.1', tensor([0]), tensor([0]).unsqueeze(0), torch.tensor([[True]]), is_recompute=True)
    other.finish()


def test_actual_router_drops_are_preserved_and_parser_rejects_them():
    batch = fill_batch(0, drop=True)
    _, routers = batch.finish()
    assert routers['trunk.0']['omitted_assignments'] == 1
    assert routers['trunk.0']['useful_assignments'] == 13


def test_wrong_attention_counts_and_missing_mtp_are_rejected():
    batch = fill_batch(0)
    batch._qsa['trunk.1']['attention'][6] = 0b111
    with pytest.raises(ValueError, match='attention mask disagrees'):
        batch.finish()
    batch = fill_batch(0)
    batch._mtp = None
    with pytest.raises(MissingGeometryObservation, match='MTP'):
        batch.finish()


def test_router_duplicate_ids_and_wrong_vision_shape_fail():
    batch = MicrobatchGeometry(0, real_lengths=[4], physical_length=4,
                               layer_types=['full_attention'], num_experts=4, topk=2,
                               block_size=4, budget_blocks=2, spatial_merge_size=2)
    with pytest.raises(ValueError, match='duplicate expert'):
        batch.observe_router('trunk.0', tensor([[1, 1]] * 4), torch.ones(4, dtype=torch.bool))
    with pytest.raises(ValueError, match='do not match'):
        batch.observe_vision(tensor([[1, 2, 2]]), torch.zeros(3, 2), torch.zeros(1, 2))


def test_omitting_empty_teacher_event_is_incomplete():
    batch = fill_batch(0)
    batch._qsa['mtp.0']['teacher_seen'] = False
    with pytest.raises(MissingGeometryObservation, match='mtp.0 teacher'):
        batch.finish()


def test_missing_physical_evidence_is_not_filled_from_useful_counts():
    batch = fill_batch(0)
    batch._execution_qsa['mtp.0']['projection'] = None
    audit, _ = batch.finish()
    assert 'mtp.0' not in audit['execution']['qsa']
    assert audit['mtp_tokens'] == 5 and audit['execution']['mtp_tokens'] == 8


def test_query_chunk_bound_and_same_count_wrong_token_ids_are_rejected():
    batch = fill_batch(0)
    with pytest.raises(ValueError, match='bounded chunk'):
        batch.observe_selection('trunk.1', torch.arange(65), torch.ones((65, 1), dtype=torch.bool),
                                torch.ones((65, 1), dtype=torch.bool))
    # Same count but wrong key positions must not pass the selection check.
    batch._qsa['trunk.1']['attention'][6] = 0b10111
    with pytest.raises(ValueError, match='attention mask disagrees'):
        batch.finish()
