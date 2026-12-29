import json
from pathlib import Path

import pytest
from tools.estimate_flash_mfu_window import qsa_proxy
from tools.verify_flash_mfu_runtime_geometry import verify


def fake_audit(root: Path):
    config = root / 'model.json'
    config.write_text(json.dumps({'text_config': {'indexer_compress_ratio': 4, 'indexer_budget': 1024,
        'layer_types': [], 'mtp_num_hidden_layers': 1, 'vocab_size': 32},
        'vision_config': {'spatial_merge_size': 2}}))
    counts = qsa_proxy([4], 4, 1024, mtp=True)
    row = {'name': 'mtp', 'microbatch_index': 0, 'valid_lengths': [4], 'mtp': True,
           'main_attention_backend': 'DENSE_CORE_OBSERVED', 'selection_type': '_DenseQSASelection',
           'useful_main_queries': counts['indexer_tokens'],
           'useful_candidate_block_pairs_from_lengths': counts['candidate_block_pairs'],
           'kl_selected_block_pairs': counts['selected_block_pairs'],
           'kl_teacher_token_pairs': counts['teacher_token_pairs'],
           'useful_main_visible_token_pairs': counts['attention_pairs']}
    audit = {'rank': 0, 'iteration': 1, 'gradient_accumulation': 1, 'microbatches': [{}],
             'qsa_observations': [row],
             'head_observations': [{'microbatch_index': 0, 'main_logits': {'shape': [8, 1, 32]},
                                    'mtp_logits': {'shape': [8, 1, 32]}}],
             'vision_observations': [{'microbatch_index': 0, 'grid_thw': [[1, 2, 2]],
                                      'input_shape': [4, 8], 'output_shape': [1, 8]}]}
    dest = root / 'training/flash_mfu_runtime/iter_0000001/rank_00000_1.json'
    dest.parent.mkdir(parents=True); dest.write_text(json.dumps(audit))
    return config, dest, audit


def test_validates_real_geometry_and_exposes_mismatch(tmp_path):
    config, dest, audit = fake_audit(tmp_path)
    result = verify([tmp_path / 'training'], config, 1, 1, 1, 1, 8)
    assert result['counts']['qsa_rows'] == 1 and not result['mismatches_first']
    audit['qsa_observations'][0]['useful_main_visible_token_pairs'] += 1
    dest.write_text(json.dumps(audit))
    result = verify([tmp_path / 'training'], config, 1, 1, 1, 1, 8)
    assert result['counts']['mismatch_attention_pairs'] == 1
    assert result['mismatches_first'][0]['field'] == 'attention_pairs'


def test_requires_every_audit_and_correct_ga(tmp_path):
    config, dest, audit = fake_audit(tmp_path)
    with pytest.raises(ValueError, match='exactly one'):
        verify([tmp_path / 'training'], config, 1, 2, 1, 1, 8)
    audit['gradient_accumulation'] = 2
    dest.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match='GA mismatch'):
        verify([tmp_path / 'training'], config, 1, 1, 1, 1, 8)
