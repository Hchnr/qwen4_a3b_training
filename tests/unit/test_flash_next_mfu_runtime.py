import json
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, aggregate_rank_records


def batch():
    return SimpleNamespace(
        input_ids=torch.tensor([[1, 2, 3, 4, 0, 0]]),
        loss_mask=torch.tensor([[0, 1, 1, 1, 0, 0]]),
        lengths=SimpleNamespace(physical=4), segment_lengths=(4, 2),
        pixel_values=torch.ones((4, 8)), image_grid_thw=torch.tensor([[1, 2, 2]]))


def output(weight):
    return SimpleNamespace(ce=weight * torch.ones((1, 6)), mtp=weight * torch.ones((1, 6)),
                           qsa_queries=(1,) * 12 + (0,))


class Record:
    def __init__(self, slot=0): self.slot = slot
    def to_record(self): return {'global_id': self.slot, 'sequence_length': 4, 'supervised_tokens': 3}


def make_audit(tmp_path, rank, *, slot=0):
    ticks = iter((10., 12. + rank))
    sync = []
    audit = FlashRuntimeAudit(tmp_path, 1, rank=rank, world_size=2, dp_rank=rank, dp_size=2,
                              synchronize=lambda: sync.append(True), clock=lambda: next(ticks))
    audit.begin(1)
    w = torch.nn.Parameter(torch.tensor(2.))
    o = output(w)
    audit.observe(batch(), o)
    (o.ce.sum() + o.mtp.sum()).backward()
    assert w.grad.item() == 12.0
    audit.end()
    payload = audit.commit([Record(slot)], None)
    assert len(sync) == 2
    assert payload['microbatches'][0]['mtp_supervised_tokens'] == 3
    assert payload['microbatches'][0]['pixel_input_shape'] == [4, 8]
    assert payload['status'] == 'INCOMPLETE'
    return payload


def test_actual_staged_counts_and_slowest_rank_are_reported_without_mfu(tmp_path):
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    result = aggregate_rank_records([b, a], iteration=1, world_size=2)
    assert result['slowest_rank_seconds'] == 3
    assert result['tokens'] == dict(physical_tokens=12, nonpadding_tokens=8,
                                    supervised_tokens=6, mtp_supervised_tokens=6)
    assert result['mfu'] is None and result['status'] == 'INCOMPLETE'
    assert 'qsa_actual_backend_and_selection' in result['missing']
    files = list((tmp_path / 'flash_mfu_runtime' / 'iter_0000001').glob('*.json'))
    assert len(files) == 2
    assert json.loads(files[0].read_text())['status'] == 'INCOMPLETE'


def test_incomplete_rank_never_reports_partial_tokens(tmp_path):
    a = make_audit(tmp_path, 0)
    result = aggregate_rank_records([a], iteration=1, world_size=2)
    assert 'rank_records' in result['missing'] and 'tokens' not in result
    with pytest.raises(ValueError, match='duplicate'):
        aggregate_rank_records([a, a], iteration=1, world_size=2)
    a['microbatches'][0]['global_id'] = 3
    with pytest.raises(ValueError, match='microbatch'):
        aggregate_rank_records([a], iteration=1, world_size=2)


def test_unsampled_step_has_no_sync_or_forward_effect(tmp_path):
    sync = []
    audit = FlashRuntimeAudit(tmp_path, 2, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: sync.append(True))
    audit.begin(1)
    w = torch.nn.Parameter(torch.tensor(2.))
    o = output(w)
    audit.observe(batch(), o)
    o.ce.sum().backward()
    audit.end()
    assert audit.commit([], None) is None and w.grad.item() == 6
    assert not sync and not list(tmp_path.iterdir())


def test_checkpoint_observation_requires_real_matching_replay(tmp_path):
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    hidden = {'shape': [6, 1, 3], 'dtype': 'torch.bfloat16', 'requires_grad': True}
    logits = {'shape': [6, 1, 7], 'dtype': 'torch.bfloat16', 'requires_grad': True}
    for record in (a, b):
        def events():
            return [{'phase': phase, 'hidden': hidden.copy(), 'logits': logits.copy(), 'grad_enabled': True,
                     'mcore_recompute': phase == 'recompute'}
                    for phase in ('forward', 'recompute')]
        record['head_observations'] = [
            {'microbatch_index': 0, 'main_hidden': hidden.copy(), 'mtp_hidden': hidden.copy(),
             'main_logits': logits.copy(), 'mtp_logits': logits.copy(),
             'checkpoint_events': {'main': events(), 'mtp': events()}}
        ]
    result = aggregate_rank_records([a, b], iteration=1, world_size=2)
    assert result['observed_heads'] == {'main_projected_rows': 12, 'mtp_projected_rows': 12}
    b['head_observations'][0]['checkpoint_events']['main'][1]['mcore_recompute'] = False
    with pytest.raises(ValueError, match='Megatron replay marker'):
        aggregate_rank_records([a, b], iteration=1, world_size=2)
    b['head_observations'][0]['checkpoint_events']['main'][1]['mcore_recompute'] = True
    b['head_observations'][0]['checkpoint_events']['mtp'].pop()
    with pytest.raises(ValueError, match='replay observation'):
        aggregate_rank_records([a, b], iteration=1, world_size=2)


def test_router_rows_are_aggregated_only_when_every_layer_is_observed(tmp_path):
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    names = [f'trunk.{i}' for i in range(48)] + ['mtp.0']
    for record in (a, b):
        layers = []
        for name in names:
            useful = 3 if name == 'mtp.0' else 4
            layers.append({'layer': name, 'topk': 2, 'tokens': 6, 'expected_assignments': 12,
                           'actual_assignments': 12, 'omitted_assignments': 0, 'expert_counts': [6, 6],
                           'useful_tokens': useful, 'useful_assignments': 2 * useful})
        record['router'] = {'iteration': 1, 'rank': record['rank'], 'microbatches': 1, 'layers': layers}
        record['missing'].remove('router_metrics')
    result = aggregate_rank_records([a, b], iteration=1, world_size=2)
    assert result['router_layers']['mtp.0'] == {'physical_tokens': 12, 'physical_assignments': 24,
                                               'useful_tokens': 6, 'useful_assignments': 12}
    assert result['router_layers']['trunk.0']['useful_tokens'] == 8
    b['router']['layers'].pop()
    with pytest.raises(ValueError, match='layers'):
        aggregate_rank_records([a, b], iteration=1, world_size=2)


def test_qsa_observations_use_real_selection_in_bounded_chunks(tmp_path):
    from qwen_sft.megatron.flash_next.mfu_runtime import capture_forward, record_qsa
    ids = torch.tensor([[-1,-1],[-1,-1],[-1,-1],[0,-1],[0,-1],[0,-1],
                        [0,-1],[0,1],[0,1]])
    ticks = iter((1., 2.))
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=lambda: next(ticks))
    indexer = object()
    audit.qsa_names[id(indexer)] = 'language_model.decoder.layers.3.self_attention.indexer'
    audit.begin(1)
    query = torch.zeros((9, 1, 1))
    with capture_forward(audit):
        record_qsa(indexer, [ids], [9], block_size=4, mtp=False, query_chunk=3, query=query)
        record_qsa(indexer, [ids], [9], block_size=4, mtp=True, query_chunk=3, query=query)
    audit.end()
    trunk, mtp = audit.qsa
    assert (trunk['kl_queries'], trunk['kl_candidate_score_cells'], trunk['kl_selected_block_pairs'],
            trunk['kl_teacher_token_pairs']) == (6, 9, 8, 39)
    assert (mtp['kl_queries'], mtp['kl_candidate_score_cells'], mtp['kl_selected_block_pairs'],
            mtp['kl_teacher_token_pairs']) == (5, 7, 6, 30)


def test_qsa_aggregation_rejects_duplicate_and_requires_all_layers(tmp_path):
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    names = [f'language_model.decoder.layers.{i}.self_attention.indexer' for i in range(3, 48, 4)]
    names += ['mtp.decoder.layers.0.self_attention.indexer']
    for record in (a, b):
        record['qsa_observations'] = [
            {'name': name, 'microbatch_index': 0, 'mtp': i == 12, 'indexer_input_rows': 6, 'block_size': 4,
             'kl_queries': 0 if i == 12 else 1, 'kl_candidate_score_cells': 0 if i == 12 else 1,
             'kl_selected_block_pairs': 0 if i == 12 else 1, 'kl_teacher_token_pairs': 0 if i == 12 else 4}
            for i, name in enumerate(names)]
    result = aggregate_rank_records([a, b], iteration=1, world_size=2)
    assert result['qsa_kl_layers']['trunk.3']['kl_teacher_token_pairs'] == 8
    assert result['qsa_kl_layers']['mtp.0']['kl_queries'] == 0
    b['qsa_observations'].append(b['qsa_observations'][0])
    result = aggregate_rank_records([a, b], iteration=1, world_size=2)
    assert 'qsa_kl_layers' not in result and 'qsa_layer_observations' in result['missing']
