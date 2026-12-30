"""Window candidates never become accepted timing without complete evidence."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools'))
from flash_next_qualify_diagnostic_window import publish, qualify
from test_flash_next_collect_local_diagnostic import _fixture


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) + '\n')


def _manifest(archive, node, kind):
    root = archive/f'node{node}'/kind
    entries = []
    for path in sorted(root.rglob('*')):
        if path.is_file():
            data = path.read_bytes()
            entries.append({'path': path.relative_to(root).as_posix(), 'size': len(data),
                            'sha256': hashlib.sha256(data).hexdigest()})
    _write(archive/f'node{node}-{kind}-manifest.json', {'entries': entries, 'forbidden': []})


def setup_archive(tmp_path, *, ga=1):
    steps = 52
    run, outputs = _fixture(tmp_path, steps=steps, ga=ga)
    archive = tmp_path/'archive'; archive.mkdir()
    for node in range(2):
        node_dir = archive/f'node{node}'; node_dir.mkdir()
        outputs[node].rename(node_dir/'training')
        (tmp_path/f'control{node}').rename(node_dir/'control')
        root = node_dir/'training'
        for rank in range(node * 8, (node + 1) * 8):
            path = root/'trace'/f'dp_rank_{rank:05d}.jsonl'
            traces = [json.loads(line) for line in path.read_text().splitlines()]
            for row in traces:
                row.update(sequence_length=2, physical_sequence_length=4, padding_tokens=2, supervised_tokens=1)
            path.write_text(''.join(json.dumps(row) + '\n' for row in traces))
            path = root/'router_metrics'/f'dp_rank_{rank:05d}.jsonl'
            routers = [json.loads(line) for line in path.read_text().splitlines()]
            for row in routers:
                for layer in row['layers']:
                    layer['tokens'] = 4 * ga
            path.write_text(''.join(json.dumps(row) + '\n' for row in routers))
            for iteration in range(1, 51):
                record = {'schema_version': 1, 'status': 'INCOMPLETE', 'rank': rank, 'world_size': 16,
                          'dp_rank': rank, 'dp_size': 16, 'iteration': iteration, 'elapsed_seconds': 2.0,
                          'gradient_accumulation': ga, 'missing': ['qsa_actual_backend_and_selection'],
                          'microbatches': [{'global_id': (iteration - 1) * ga + slot, 'physical_tokens': 4,
                              'nonpadding_tokens': 2, 'supervised_tokens': 1, 'mtp_supervised_tokens': 1}
                                           for slot in range(ga)],
                          'router': routers[iteration - 1], 'qsa_observations': []}
                _write(root/'flash_mfu_runtime'/f'iter_{iteration:07d}'/f'rank_{rank:05d}_42.json', record)
    _write(archive/'node0/training/run_config.json', {'diagnostic_output_mode': 'node-local',
        'diagnostic_mfu': {'window': [1, 50], 'session': 'session-a', 'interval': 1}})
    _write(archive/'node0/training/flash_mfu_window/session-a/candidate.json', {
        'status': 'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES',
        'session': 'session-a', 'world_size': 16,
        'timing_scope': 'coordinator_monotonic_encloses_all_ranks_and_updates',
        'first_iteration': 1, 'last_iteration': 50, 'coordinator_start_ns': 1_000_000_000,
        'coordinator_end_ns': 11_000_000_000, 'completed_updates_per_rank': 50})
    _write(archive/'validation.json', {'status': 'DIAGNOSTIC_COMPLETE', 'issues': [],
        'collection': {'run_dir': str(run), 'steps': steps, 'ga': ga, 'exit_codes': [0, 0]}})
    for node in range(2):
        for kind in ('training', 'control'):
            _manifest(archive, node, kind)
    return run, archive


@pytest.mark.parametrize('ga', [1, 3])
def test_complete_16_rank_timing_is_not_mfu_and_is_one_shot(tmp_path, ga):
    _, archive = setup_archive(tmp_path, ga=ga)
    result = publish(archive, session='session-a')
    assert result['status'] == 'DIAGNOSTIC_TIMING_QUALIFIED_MFU_INCOMPLETE'
    assert result['elapsed_seconds'] == 10.0 and result['completed_updates'] == 50
    assert result['mfu'] is None and len(result['per_step']) == 50
    assert result['per_step'][0]['tokens']['nonpadding_tokens'] == 32 * ga
    assert (archive/'qualified_timing.json').is_file()
    with pytest.raises(FileExistsError):
        publish(archive, session='session-a')


@pytest.mark.parametrize('case', ['exit_failure', 'missing_rank', 'tampered_file', 'router_mismatch',
                                  'short_candidate', 'duplicate_candidate', 'bad_snapshot', 'foreign_rank'])
def test_failure_never_publishes_qualified_timing(tmp_path, case):
    run, archive = setup_archive(tmp_path)
    root = archive/'node0/training'
    candidate = root/'flash_mfu_window/session-a/candidate.json'
    if case == 'exit_failure':
        (run/'diagnostic-node1/exit').write_text('143\n')
    elif case == 'missing_rank':
        (root/'flash_mfu_runtime/iter_0000002/rank_00000_42.json').unlink()
        _manifest(archive, 0, 'training')
    elif case == 'tampered_file':
        candidate.write_text(candidate.read_text() + ' ')
    elif case == 'router_mismatch':
        path = root/'flash_mfu_runtime/iter_0000002/rank_00000_42.json'
        record = json.loads(path.read_text()); record['router']['layers'][0]['topk'] += 1
        _write(path, record); _manifest(archive, 0, 'training')
    elif case == 'short_candidate':
        record = json.loads(candidate.read_text()); record['last_iteration'] = 49
        _write(candidate, record); _manifest(archive, 0, 'training')
    elif case == 'duplicate_candidate':
        dest = archive/'node1/training/flash_mfu_window/session-a/candidate.json'
        _write(dest, json.loads(candidate.read_text())); _manifest(archive, 1, 'training')
    elif case == 'foreign_rank':
        src = root/'flash_mfu_runtime/iter_0000002/rank_00000_42.json'
        _write(src.parent/'rank_00008_43.json', json.loads(src.read_text()))
        _manifest(archive, 0, 'training')
    else:
        path = root/'run_config.json'; record = json.loads(path.read_text())
        record['diagnostic_mfu']['interval'] = 2
        _write(path, record); _manifest(archive, 0, 'training')
    with pytest.raises((ValueError, FileNotFoundError)):
        publish(archive, session='session-a')
    assert not (archive/'qualified_timing.json').exists()
