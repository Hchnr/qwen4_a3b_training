import json
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, _router_geometry, aggregate_rank_records


def batch():
    return SimpleNamespace(
        input_ids=torch.tensor([[1, 2, 3, 4, 0, 0]]),
        loss_mask=torch.tensor([[0, 1, 1, 1, 0, 0]]),
        lengths=SimpleNamespace(physical=4), segment_lengths=(4, 2),
        pixel_values=torch.ones((4, 8)), image_grid_thw=torch.tensor([[1, 2, 2]]))


def test_router_geometry_rejects_vacuous_or_crossing_segments():
    assert _router_geometry([{'physical_tokens': 0, 'nonpadding_tokens': 0, 'segment_lengths': []}]) is None
    assert _router_geometry([{'physical_tokens': 6, 'nonpadding_tokens': 4, 'segment_lengths': [5, 1]}]) is None
    assert _router_geometry([{'physical_tokens': 6, 'nonpadding_tokens': 4, 'segment_lengths': [1, 3, 2]}]) == (6, 4, 2)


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
        record['router'] = {'iteration': 1, 'rank': record['rank'], 'microbatches': 1,
                            'first_global_slot': 0, 'layers': layers}
        record['missing'].remove('router_metrics')
    result = aggregate_rank_records([a, b], iteration=1, world_size=2)
    assert result['router_output_per_token_topk_verified'] is False
    assert result['router_layers']['mtp.0'] == {'physical_tokens': 12, 'physical_assignments': 24,
                                               'useful_tokens': 6, 'useful_assignments': 12}
    assert result['router_layers']['trunk.0']['useful_tokens'] == 8
    for record in (a, b):
        for layer in record['router']['layers']:
            layer['invalid_token_rows'] = 0
    assert aggregate_rank_records([a, b], iteration=1, world_size=2)['router_output_per_token_topk_verified'] is True
    b['router']['first_global_slot'] = 999
    assert aggregate_rank_records([a, b], iteration=1, world_size=2)['router_output_per_token_topk_verified'] is False
    b['router']['first_global_slot'] = 0
    layer = b['router']['layers'][0]
    original = dict(layer)
    layer.update(tokens=0, expected_assignments=0, actual_assignments=0, expert_counts=[0, 0],
                 useful_tokens=0, useful_assignments=0)
    assert aggregate_rank_records([a, b], iteration=1, world_size=2)['router_output_per_token_topk_verified'] is False
    layer.update(original)
    b['microbatches'][0]['segment_lengths'] = [5, 1]
    assert aggregate_rank_records([a, b], iteration=1, world_size=2)['router_output_per_token_topk_verified'] is False
    b['microbatches'][0]['segment_lengths'] = [4, 2]
    b['router']['layers'][0]['invalid_token_rows'] = 1
    with pytest.raises(ValueError, match='per-token router'):
        aggregate_rank_records([a, b], iteration=1, world_size=2)
    b['router']['layers'][0]['invalid_token_rows'] = 0
    b['router']['layers'][0]['expert_counts'] = [13, -1]
    with pytest.raises(ValueError, match='invalid or dropped'):
        aggregate_rank_records([a, b], iteration=1, world_size=2)
    b['router']['layers'][0]['expert_counts'] = [6, 6]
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


def test_dense_core_backend_observation_is_scoped_and_does_not_change_gradient():
    from qwen_sft.megatron.flash_next.mfu_runtime import observe_core_backend
    class Core(torch.nn.Module):
        def __init__(self, dense):
            super().__init__()
            self.dense_core_attention = torch.nn.Identity()
            self.dense = dense
        def forward(self, x):
            return (self.dense_core_attention(x) if self.dense else x) * 2
    for is_dense, label in [(True, 'DENSE_CORE_OBSERVED'), (False, 'SPARSE_OR_UNKNOWN')]:
        core = Core(is_dense)
        record = {}
        x = torch.tensor([3.], requires_grad=True)
        with observe_core_backend(record, core):
            y = core(x)
        y.backward()
        assert x.grad.item() == 2 and y.item() == 6
        assert record['main_attention_backend'] == label
        assert not core.dense_core_attention._forward_hooks
    core = Core(True)
    record = {}
    with pytest.raises(RuntimeError):
        with observe_core_backend(record, core):
            raise RuntimeError('injected')
    assert record['main_attention_backend'] == 'FAILED'
    assert not core.dense_core_attention._forward_hooks


def test_real_vision_and_head_shapes_are_sampled_without_detaching(tmp_path):
    from qwen_sft.megatron.flash_next.mfu_runtime import capture_forward, record_heads, record_vision
    ticks = iter((1., 2.))
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=lambda: next(ticks))
    audit.begin(1)
    grid = torch.tensor([[1, 2, 2]])
    pixels = torch.randn(4, 3, requires_grad=True)
    hidden = pixels * 2
    logits = hidden @ torch.ones(3, 7)
    with capture_forward(audit):
        record_vision(pixels, grid, hidden)
        record_heads(hidden, hidden, logits, logits)
    grid.add_(10)  # saved actual geometry is a snapshot, not a live reference
    b = batch(); o = output(logits.sum())
    audit.observe(b, o)
    (o.ce.sum() + o.mtp.sum()).backward()
    assert pixels.grad is not None and bool(pixels.grad.ne(0).all())
    audit.end()
    payload = audit.commit([Record()], None)
    assert payload['vision_observations'][0]['grid_thw'] == [[1, 2, 2]]
    assert payload['vision_observations'][0]['input_shape'] == [4, 3]
    assert payload['vision_observations'][0]['output_requires_grad'] is True
    assert payload['head_observations'][0]['main_logits']['shape'] == [4, 7]
    assert payload['head_observations'][0]['mtp_logits']['requires_grad'] is True
    assert payload['status'] == 'INCOMPLETE'
    assert 'flops_calibration_and_backward_graph' in payload['missing']


def test_real_selection_records_useful_main_attention_and_mtp_tail(tmp_path):
    from qwen_sft.megatron.flash_next.mfu_runtime import capture_forward, record_qsa
    ids = torch.tensor([[-1,-1],[-1,-1],[-1,-1],[0,-1],[0,-1],[0,-1],
                        [0,-1],[0,1],[0,1]])
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=iter((1., 2.)).__next__)
    audit.begin(1)
    with capture_forward(audit):
        for mtp in (False, True):
            record_qsa(object(), [ids], [9], block_size=4, mtp=mtp, query_chunk=3,
                       query=torch.zeros((11, 1, 1)), selection=SimpleNamespace(all_selected=True))
    audit.end()
    trunk, mtp = audit.qsa
    assert (trunk['useful_main_queries'], trunk['useful_main_selected_block_pairs'],
            trunk['useful_main_visible_token_pairs']) == (9, 8, 45)
    assert (mtp['useful_main_queries'], mtp['useful_main_selected_block_pairs'],
            mtp['useful_main_visible_token_pairs']) == (8, 6, 36)
    assert trunk['indexer_input_rows'] == 11 and trunk['selection_all_selected'] is True
    assert trunk['useful_candidate_block_pairs_from_lengths'] == 8
    assert mtp['useful_candidate_block_pairs_from_lengths'] == 6
    assert trunk['main_attention_backend'] == 'UNOBSERVED'


def _populate_forward_observations(record):
    record['vision_observations'] = [{'microbatch_index': 0, 'input_shape': [4, 8],
                                      'output_shape': [1, 5], 'grid_thw': [[1, 2, 2]],
                                      'output_requires_grad': True}]
    dims = {'main_hidden': [6, 1, 5], 'mtp_hidden': [6, 1, 5],
            'main_logits': [6, 1, 12], 'mtp_logits': [6, 1, 12]}
    record['head_observations'] = [{'microbatch_index': 0,
                                    **{key: {'shape': value, 'requires_grad': True} for key, value in dims.items()}}]
    names = [f'language_model.decoder.layers.{i}.self_attention.indexer' for i in range(3, 48, 4)]
    names += ['mtp.decoder.layers.0.self_attention.indexer']
    record['qsa_observations'] = []
    for i, name in enumerate(names):
        mtp = i == 12
        record['qsa_observations'].append(
            {'name': name, 'microbatch_index': 0, 'mtp': mtp, 'indexer_input_rows': 6, 'block_size': 4,
             'valid_lengths': [4, 0], 'selection_type': '_DenseQSASelection',
             'main_attention_backend': 'DENSE_CORE_OBSERVED', 'dense_core_calls': 1,
             'useful_main_queries': 3 if mtp else 4, 'useful_main_selected_block_pairs': 0 if mtp else 1,
             'useful_candidate_block_pairs_from_lengths': 0 if mtp else 1,
             'useful_main_visible_token_pairs': 6 if mtp else 10,
             'kl_queries': 0 if mtp else 1, 'kl_candidate_score_cells': 0 if mtp else 1,
             'kl_selected_block_pairs': 0 if mtp else 1, 'kl_teacher_token_pairs': 0 if mtp else 4})


def test_forward_observations_aggregate_world_without_claiming_mfu(tmp_path):
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    _populate_forward_observations(a); _populate_forward_observations(b)
    result = aggregate_rank_records([a, b], iteration=1, world_size=2)
    assert result['observed_vision'] == {'raw_patch_rows': 8, 'vision_output_rows': 2, 'frames': 2,
                                         'frame_attention_pairs_from_grid': 32}
    assert result['observed_heads'] == {'main_projected_rows': 12, 'mtp_projected_rows': 12}
    assert result['observed_qsa_main_layers']['trunk.3'] == {
        'useful_queries': 8, 'useful_candidate_block_pairs_from_lengths': 2,
        'useful_selected_block_pairs': 2, 'useful_visible_token_pairs': 20,
        'dense_core_observed': 2, 'sparse_or_unknown': 0}
    assert result['observed_qsa_main_layers']['mtp.0']['useful_visible_token_pairs'] == 12
    assert result['status'] == 'INCOMPLETE' and result['mfu'] is None
    assert 'flops_calibration_and_backward_graph' in result['missing']


@pytest.mark.parametrize('failure', ['missing', 'duplicate', 'bad_grid', 'detached', 'bad_head_rows', 'bad_qsa_pairs'])
def test_bad_forward_observations_never_yield_global_totals(tmp_path, failure):
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    _populate_forward_observations(a); _populate_forward_observations(b)
    if failure == 'missing':
        b['vision_observations'] = []
        result = aggregate_rank_records([a, b], iteration=1, world_size=2)
        assert 'observed_vision' not in result and 'vision_forward_observations' in result['missing']
        return
    if failure == 'duplicate':
        b['head_observations'].append(b['head_observations'][0])
    elif failure == 'bad_grid':
        b['vision_observations'][0]['grid_thw'][0][1] = 3
    elif failure == 'detached':
        b['head_observations'][0]['main_logits']['requires_grad'] = False
    elif failure == 'bad_head_rows':
        b['head_observations'][0]['mtp_logits']['shape'][0] = 5
    else:
        b['qsa_observations'][0]['useful_main_visible_token_pairs'] = 11
    with pytest.raises(ValueError):
        aggregate_rank_records([a, b], iteration=1, world_size=2)


def test_runtime_observations_feed_useful_workload_without_claiming_mfu(tmp_path):
    from qwen_sft.megatron.flash_next.mfu_runtime import runtime_to_trace_audits
    from qwen_sft.megatron.flash_next.mfu_trace import workload_from_step
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    _populate_forward_observations(a); _populate_forward_observations(b)
    audits = runtime_to_trace_audits([b, a], iteration=1, world_size=2)
    assert [item['rank'] for item in audits] == [0, 1]
    assert audits[0]['microbatches'][0]['qsa']['trunk.3'] == {
        'indexer_tokens': 4, 'attention_pairs': 10, 'candidate_block_pairs': 1,
        'selected_block_pairs': 1, 'teacher_token_pairs': 4}
    text = {'num_hidden_layers': 48,
            'layer_types': ['full_attention' if i % 4 == 3 else 'linear_attention' for i in range(48)],
            'num_experts': 2, 'num_experts_per_tok': 2, 'indexer_compress_ratio': 4,
            'indexer_budget': 8, 'mtp_num_hidden_layers': 1}
    model = {'text_config': text, 'vision_config': {'spatial_merge_size': 2}}
    traces, routers = [], []
    for rank in range(2):
        sample = {'sequence_length': 4, 'grid': [[1, 2, 2]], 'vision_tokens': 1}
        traces.append({'rank': rank, 'iteration': 1, 'global_id': 0, 'optimizer_step': 1,
                       'sequence_length': 4, 'physical_sequence_length': 6, 'padding_tokens': 2,
                       'segment_lengths': [4, 2], 'samples': [sample], 'grid': [[1, 2, 2]],
                       'vision_tokens': 1, 'vision_forwards': 1})
        layers = []
        for name in [f'trunk.{i}' for i in range(48)] + ['mtp.0']:
            useful = 3 if name == 'mtp.0' else 4
            layers.append({'layer': name, 'topk': 2, 'tokens': 6, 'expected_assignments': 12,
                           'actual_assignments': 12, 'omitted_assignments': 0, 'expert_counts': [6, 6],
                           'useful_tokens': useful, 'useful_assignments': 2 * useful})
        routers.append({'rank': rank, 'iteration': 1, 'first_global_slot': 0, 'microbatches': 1, 'layers': layers})
    work = workload_from_step(model, traces, routers, audits, iteration=1, world_size=2, gradient_accumulation=1)
    assert work['status'] == 'COMPLETE'
    assert work['work']['layers'][3]['attention_pairs'] == 20
    assert work['work']['mtp']['attention_pairs'] == 12
    assert work['execution']['status'] == 'INCOMPLETE' and work['execution']['work'] is None
    assert audits[0]['provenance'].endswith('useful rows derived from valid lengths')


def test_runtime_to_trace_audits_fails_closed_when_backend_or_rank_missing(tmp_path):
    from qwen_sft.megatron.flash_next.mfu_runtime import runtime_to_trace_audits
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    _populate_forward_observations(a); _populate_forward_observations(b)
    with pytest.raises(ValueError, match='incomplete'):
        runtime_to_trace_audits([a], iteration=1, world_size=2)
    b['qsa_observations'][0].update(main_attention_backend='SPARSE_OR_UNKNOWN', dense_core_calls=0)
    with pytest.raises(ValueError, match='unresolved sparse'):
        runtime_to_trace_audits([a, b], iteration=1, world_size=2)


def test_cli_writes_non_overwriting_workload_inputs_and_refuses_incomplete(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    a, b = make_audit(tmp_path, 0), make_audit(tmp_path, 1)
    _populate_forward_observations(a); _populate_forward_observations(b)
    directory = tmp_path / 'input'; directory.mkdir()
    for record in (a, b):
        (directory / f"rank_{record['rank']}.json").write_text(json.dumps(record))
    output = tmp_path / 'workload-inputs.json'
    command = [sys.executable, str(root / 'tools/flash_next_mfu_runtime.py'), str(directory),
               '--iteration', '1', '--world-size', '2', '--trace-audits-out', str(output)]
    env = dict(os.environ, PYTHONPATH=str(root / 'src'))
    first = subprocess.run(command, env=env, capture_output=True, text=True)
    assert first.returncode == 0 and len(json.loads(output.read_text())) == 2
    assert json.loads(first.stdout)['mfu'] is None
    assert subprocess.run(command, env=env, capture_output=True).returncode != 0
    output.unlink()
    b['qsa_observations'][0].update(main_attention_backend='SPARSE_OR_UNKNOWN', dense_core_calls=0)
    (directory / 'rank_1.json').write_text(json.dumps(b))
    assert subprocess.run(command, env=env, capture_output=True).returncode != 0
    assert not output.exists()


def test_packed_documents_count_queries_without_cross_document_attention(tmp_path):
    from qwen_sft.megatron.flash_next.mfu_runtime import capture_forward, record_qsa
    # Each document starts block numbering at zero; last segment is padding.
    docs = [torch.tensor([[-1], [-1], [-1], [0], [0], [0], [0]]),
            torch.tensor([[-1], [-1], [-1], [0], [0]]), torch.empty((0, 1), dtype=torch.long)]
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=iter((1., 2.)).__next__)
    audit.begin(1)
    with capture_forward(audit):
        for mtp in (False, True):
            record_qsa(object(), docs, [7, 5, 0], block_size=4, mtp=mtp,
                       query_chunk=3, query=torch.zeros((16, 1, 1)))
    audit.end()
    trunk, mtp = audit.qsa
    assert (trunk['useful_main_queries'], trunk['useful_main_visible_token_pairs'],
            trunk['useful_candidate_block_pairs_from_lengths']) == (12, 43, 6)
    assert (mtp['useful_main_queries'], mtp['useful_main_visible_token_pairs'],
            mtp['useful_candidate_block_pairs_from_lengths']) == (10, 31, 4)
    assert trunk['indexer_input_rows'] == 16
