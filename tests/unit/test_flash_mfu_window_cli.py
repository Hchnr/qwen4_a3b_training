import copy
import json
from argparse import Namespace
from collections import Counter
from unittest.mock import patch

import pytest

from tools.estimate_flash_mfu_window import qsa_proxy, run


def test_closed_form_qsa_proxy_matches_direct_geometry():
    for ratio in (1, 2, 4, 7):
        for budget in (ratio, 2 * ratio, 8 * ratio):
            for length in range(81):
                for mtp in (False, True):
                    expected = Counter(indexer_tokens=max(0, length - int(mtp)))
                    for pos in range(max(0, length - int(mtp))):
                        blocks, tail = divmod(pos + 1, ratio)
                        selected = min(blocks, budget // ratio)
                        pairs = selected * ratio + tail
                        expected.update(candidate_block_pairs=blocks, selected_block_pairs=selected,
                                        attention_pairs=pairs, teacher_token_pairs=pairs if blocks else 0)
                    assert qsa_proxy([length], ratio, budget, mtp) == expected


def _fixture(tmp_path):
    config = {'text_config': {'layer_types': ['full_attention'], 'num_hidden_layers': 1,
              'num_experts_per_tok': 2, 'num_experts': 2, 'indexer_compress_ratio': 2,
              'indexer_budget': 4, 'mtp_num_hidden_layers': 1},
              'vision_config': {'spatial_merge_size': 1}}
    model = tmp_path / 'config.json'
    model.write_text(json.dumps(config))
    weights = tmp_path / 'weights.json'
    weights.write_text('{}')
    training = tmp_path / 'training'
    (training / 'trace').mkdir(parents=True)
    (training / 'router_metrics').mkdir()
    for rank in range(2):
        trace = []
        for slot in range(4, 6):
            trace.append({'iteration': 3, 'global_id': slot, 'rank': rank, 'optimizer_step': 3,
                          'vision_forwards': 2, 'sequence_length': 3, 'physical_sequence_length': 4,
                          'padding_tokens': 1, 'segment_lengths': [3, 1], 'vision_tokens': 1,
                          'grid': [[1, 1, 1]], 'supervised_tokens': 1, 'mtp_loss_tokens': 1,
                          'samples': [{'sequence_length': 3, 'grid': [[1, 1, 1]], 'vision_tokens': 1}]})
        layers = []
        for layer, useful in [('trunk.0', 6), ('mtp.0', 4)]:
            layers.append({'layer': layer, 'tokens': 8, 'topk': 2, 'useful_tokens': useful,
                           'useful_assignments': useful * 2, 'expected_assignments': 16,
                           'actual_assignments': 16, 'omitted_assignments': 0, 'expert_counts': [8, 8]})
        route = {'rank': rank, 'iteration': 3, 'first_global_slot': 4, 'microbatches': 2, 'layers': layers}
        (training / 'trace' / f'dp_rank_{rank:05d}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in trace))
        (training / 'router_metrics' / f'dp_rank_{rank:05d}.jsonl').write_text(json.dumps(route) + '\n')
    log = tmp_path / 'train.log'
    log.write_text('iteration 3/ 20 | elapsed time per iteration (ms): 1000.0 | number of skipped iterations: 0 | number of nan iterations: 0\n')
    return Namespace(first=3, last=3, ga=2, world=2, ranks_per_node=2, seqlen=4,
                     node_training=[str(training)], model_config=str(model), weight_shapes=str(weights),
                     log=str(log), peak=989., engram_mode='frozen', window_json=None), training


def test_ga_aggregation_and_validation(tmp_path):
    args, training = _fixture(tmp_path)
    captured = {}

    def fake_estimate(model, shapes, work, **kwargs):
        captured.update(work=copy.deepcopy(work), kwargs=kwargs)
        return {}

    with patch('tools.estimate_flash_mfu_window.estimate', fake_estimate):
        result = run(args)
    assert result['observed'] == {'nonpadding': 12, 'physical': 16, 'supervised': 4,
                                  'mtp_supervised': 4, 'samples': 4, 'mtp_useful': 8}
    assert captured['work']['layers'][0]['tokens'] == 12
    assert captured['work']['mtp']['tokens'] == 8
    assert captured['work']['vision']['raw_patches'] == 4
    assert captured['kwargs']['seconds'] == 1
    assert result['useful_tokens_per_second'] == 12
    path = training / 'router_metrics' / 'dp_rank_00001.jsonl'
    router = json.loads(path.read_text())
    router['layers'][0]['omitted_assignments'] = 1
    path.write_text(json.dumps(router) + '\n')
    with patch('tools.estimate_flash_mfu_window.estimate', fake_estimate):
        with pytest.raises(ValueError, match='router invariant'):
            run(args)


def test_missing_microbatch_fails_closed(tmp_path):
    args, training = _fixture(tmp_path)
    path = training / 'trace' / 'dp_rank_00000.jsonl'
    path.write_text(path.read_text().splitlines()[0] + '\n')
    with pytest.raises(ValueError, match='trace slots'):
        run(args)


def test_coordinator_window_is_bound_to_rank_and_steps(tmp_path):
    args, _ = _fixture(tmp_path)
    path = tmp_path / 'candidate.json'
    candidate = {'timing_scope': 'coordinator_monotonic_encloses_all_ranks_and_updates',
                 'first_iteration': 3, 'last_iteration': 3, 'world_size': 2,
                 'completed_updates_per_rank': 1, 'coordinator_start_ns': 5,
                 'coordinator_end_ns': 2_000_000_005,
                 'status': 'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES'}
    path.write_text(json.dumps(candidate))
    args.window_json = str(path)
    with patch('tools.estimate_flash_mfu_window.estimate', lambda *args, **kwargs: {}):
        result = run(args)
    assert result['useful_tokens_per_second'] == 6
    assert result['log_interval_seconds'] == 1
    candidate['last_iteration'] = 4
    path.write_text(json.dumps(candidate))
    with patch('tools.estimate_flash_mfu_window.estimate', lambda *args, **kwargs: {}):
        with pytest.raises(ValueError, match='incompatible'):
            run(args)


def test_compact_and_dense_fallback_head_rows_and_mixed_schema(tmp_path):
    args, training = _fixture(tmp_path)
    for rank in range(2):
        path = training / 'trace' / f'dp_rank_{rank:05d}.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row['head_execution'] = {
                'main': {'mode': 'dense_fallback' if rank == 0 else 'fixed_slots',
                         'projected_rows': 4 if rank == 0 else 2, 'supervised_rows': 1,
                         'useful_rows': 3 if rank == 0 else 1},
                'mtp': {'mode': 'fixed_slots', 'projected_rows': 2,
                        'supervised_rows': 1, 'useful_rows': 1}}
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    captured = {}
    def fake_estimate(model, shapes, work, **kwargs):
        captured.update(work=work)
        return {}
    with patch('tools.estimate_flash_mfu_window.estimate', fake_estimate):
        result = run(args)
    assert captured['work']['lm_head_tokens'] == 8
    assert captured['work']['mtp_head_tokens'] == 4
    assert result['heads']['recorded_microbatch_modes'] == {
        'main.dense_fallback': 2, 'main.fixed_slots': 2, 'mtp.fixed_slots': 4}
    path = training / 'trace' / 'dp_rank_00000.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    del rows[0]['head_execution']
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with patch('tools.estimate_flash_mfu_window.estimate', fake_estimate):
        with pytest.raises(ValueError, match='mixed recorded'):
            run(args)
