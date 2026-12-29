import json
import pytest
from tools.compare_flash_next_drift import compare


def _write(root, *, delta=0, wrong_input=False):
    base = root / 'node0/training'
    (base / 'trace').mkdir(parents=True)
    (base / 'router_metrics').mkdir()
    sample = {'source': 0, 'key': 'sample', 'chunk': 0, 'input_ids_hash': 'i', 'labels_hash': 'l',
              'mask_hash': 'm', 'pixels_hash': 'p', 'grid': [], 'sequence_length': 4, 'supervised_tokens': 2}
    rows = []
    for gid in (0, 1):
        rows.append({'rank': 0, 'iteration': 1, 'optimizer_step': 1, 'global_id': gid,
                     'input_ids_hash': 'bad' if wrong_input else 'i', 'labels_hash': 'l',
                     'mask_hash': 'm', 'pixels_hash': 'p', 'grid': [], 'sequence_length': 4,
                     'physical_sequence_length': 8, 'supervised_tokens': 2, 'mtp_loss_tokens': 1,
                     'segment_lengths': [4, 4], 'samples': [sample], 'local_loss_sum': 3.0,
                     'mtp_loss_sum': 4.0, 'loss': 5.0, 'grad_norm': 6.0 + delta,
                     'qsa_loss_sums': [0.1, 0.2]})
    (base / 'trace/dp_rank_00000.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    route = {'rank': 0, 'iteration': 1, 'layers': [{'layer': 'mtp', 'expert_counts': [2, 2],
              'actual_assignments': 4, 'expected_assignments': 4, 'omitted_assignments': 0}]}
    (base / 'router_metrics/dp_rank_00000.jsonl').write_text(json.dumps(route) + '\n')
    return base


def test_compare_identifies_preupdate_norm_difference(tmp_path):
    left, right = tmp_path / 'left', tmp_path / 'right'
    _write(left); _write(right, delta=.01)
    result = compare([left, right], 1, 2, 1, 1)
    assert result['input_microbatches'] == 2 and result['input_mismatch_count'] == 0
    assert result['numeric']['local_loss_sum']['different'] == 0
    assert result['numeric']['grad_norm']['different'] == 2
    assert result['router_histogram']['rank_layers'] == result['router_histogram']['exact'] == 1


def test_input_mismatch_is_not_silently_accepted_and_missing_rank_fails(tmp_path):
    left, right = tmp_path / 'left', tmp_path / 'right'
    _write(left); _write(right, wrong_input=True)
    assert compare([left, right], 1, 2, 1, 1)['input_mismatch_count'] == 2
    with pytest.raises(FileNotFoundError):
        compare([left, right], 1, 2, 2, 1)
    path = right / 'node0/training/router_metrics/dp_rank_00000.jsonl'
    row = json.loads(path.read_text()); row['layers'][0]['omitted_assignments'] = 1
    path.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='invalid or omitted'):
        compare([left, right], 1, 2, 1, 1)
