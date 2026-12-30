"""No-data source and evidence contracts for WORLD16 replay."""
import json
import os

import pytest

from tools.flash_next_stage4_world16_probe import _ids
from tools.flash_next_stage4_world16_supervisor import ROOT, evidence_valid, verify_strict_sources


@pytest.mark.skipif(os.environ.get("QWEN_STAGE4_FIXED_DATA_TEST") != "1",
                    reason="requires the private, pinned Stage4 source archive")
def test_strict_existing_fixed_data_sources_match():
    assert verify_strict_sources(ROOT) == 28


def test_private_occurrence_identity_validated_without_output():
    pack = [[{'origin_rank': 1, 'pack_slot': 40, 'sample_slot': 0},
             {'origin_rank': 2, 'pack_slot': 41, 'sample_slot': 1}]]
    assert _ids(pack) == ((1, 40, 0), (2, 41, 1))
    pack[0][0]['sample_slot'] = -1
    with pytest.raises(ValueError, match='invalid'):
        _ids(pack)


def _progress(root, *, fault=False):
    for rank in range(8):
        rows = [{'event': 'topology_verified', 'rank': rank}]
        if fault:
            rows.append({'event': 'injected_fetch_rejected', 'rank': rank})
        else:
            rows.extend({'event': 'update_complete', 'rank': rank, 'variant': name, 'step_label': step}
                        for name in ('A', 'A_prime', 'B', 'C', 'D') for step in range(10, 16))
        rows.append({'event': 'finished', 'rank': rank})
        (root / f'progress-{rank:02d}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


def test_supervisor_evidence_rejects_missing_progress_and_bad_geometry(tmp_path):
    _progress(tmp_path)
    variants = {name: [{'step_label': step, 'physical_positions': physical, 'global_qsa': [0] * 13,
                        'global_ce': 0, 'global_mtp': 0,
                        'global_valid_positions': 89279 if step < 14 else 89280,
                        'global_vision_positions': 26766 if step < 14 else 26768,
                        'global_occurrences': 110} for step in range(10, 16)]
                for name, physical in (('A', 131072), ('A_prime', 131072), ('B', 98304),
                                       ('C', 98304), ('D', 98304))}
    row = {'status': 'PASS', 'world_size': 16, 'mode': 'real', 'training_authorized': False,
           'mfu': None, 'variants': variants}
    (tmp_path / 'world16-summary.jsonl').write_text(json.dumps(row) + '\n')
    assert evidence_valid(tmp_path, 0, 'real', 'none')
    variants['D'][2]['physical_positions'] = 1
    (tmp_path / 'world16-summary.jsonl').write_text(json.dumps(row) + '\n')
    assert not evidence_valid(tmp_path, 0, 'real', 'none')
    (tmp_path / 'progress-07.jsonl').unlink()
    assert not evidence_valid(tmp_path, 0, 'real', 'none')


def test_injected_failure_is_separate_from_pass(tmp_path):
    _progress(tmp_path, fault=True)
    row = {'status': 'EXPECTED_REJECTION', 'world_size': 16, 'mode': 'synthetic',
           'fault': 'fetch15', 'training_authorized': False, 'mfu': None}
    (tmp_path / 'world16-summary.jsonl').write_text(json.dumps(row) + '\n')
    assert evidence_valid(tmp_path, 0, 'synthetic', 'fetch15')
    assert not evidence_valid(tmp_path, 0, 'synthetic', 'none')


def test_d_fault_requires_all_prior_variants_and_refuses_success(tmp_path):
    for rank in range(8):
        rows = [{'event': 'topology_verified', 'rank': rank}]
        rows.extend({'event': 'update_complete', 'rank': rank, 'variant': name, 'step_label': step}
                    for name in ('A', 'A_prime', 'B', 'C') for step in range(10, 16))
        rows.extend([{'event': 'injected_fetch_rejected', 'rank': rank}, {'event': 'finished', 'rank': rank}])
        (tmp_path / f'progress-{rank:02d}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    row = {'status': 'EXPECTED_REJECTION', 'fault': 'fetch15d', 'world_size': 16, 'mode': 'synthetic',
           'training_authorized': False, 'mfu': None}
    (tmp_path / 'world16-summary.jsonl').write_text(json.dumps(row) + '\n')
    assert evidence_valid(tmp_path, 0, 'synthetic', 'fetch15d')
    assert not evidence_valid(tmp_path, 0, 'synthetic', 'none')
