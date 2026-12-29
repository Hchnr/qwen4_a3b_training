import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location('stage_summary',
    Path(__file__).resolve().parents[2] / 'tools/flash_next_stage_profile_summary.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def record(rank, step, offset=0):
    shift = offset * 10**9
    return {'rank': rank, 'iteration': step, 'schema': 1, 'clock': 'perf_counter_ns_node_local',
            'started_ns': shift, 'reduce_started_ns': shift + 20, 'reduce_returned_ns': shift + 30,
            'host_result_ns': shift + 50, 'staging_finished_ns': shift + 60, 'finished_ns': shift + 100,
            'microbatches': [dict(fetch_started_ns=shift + 1, fetch_finished_ns=shift + 6,
                                  validation_finished_ns=shift + 8, count_finished_ns=shift + 10,
                                  consumed_ns=shift + 70),
                             dict(fetch_started_ns=shift + 11, fetch_finished_ns=shift + 16,
                                  validation_finished_ns=shift + 18, count_finished_ns=shift + 20,
                                  consumed_ns=shift + 80)]}


def test_summary_uses_local_differences_and_requires_complete_coverage(tmp_path):
    paths = []
    for rank in range(2):
        path = tmp_path / f'{rank}.jsonl'
        path.write_text('\n'.join(json.dumps(record(rank, step, rank * 100)) for step in (2, 3)))
        paths.append(path)
    result = module.read_samples(paths, world_size=2, first=2, last=3, ga=2)
    assert result['metrics']['fetch_ms']['rank_steps']['p50_ms'] == pytest.approx(10 / 1e6)
    assert result['metrics']['reduce_and_host_ms']['per_step_max_rank']['p50_ms'] == pytest.approx(30 / 1e6)
    with pytest.raises(ValueError, match='coverage'):
        module.read_samples(paths[:1], world_size=2, first=2, last=3, ga=2)
    with pytest.raises(ValueError, match='microbatch count'):
        module.read_samples(paths, world_size=2, first=2, last=3, ga=1)
    paths[0].write_text(paths[0].read_text() + '\n' + json.dumps(record(0, 2)))
    with pytest.raises(ValueError, match='duplicate'):
        module.read_samples(paths, world_size=2, first=2, last=3, ga=2)


def test_summary_rejects_bad_order(tmp_path):
    item = record(0, 1)
    item['microbatches'][1]['consumed_ns'] = item['finished_ns'] + 1
    path = tmp_path / '0.jsonl'
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError, match='timestamps'):
        module.read_samples([path], world_size=1, first=1, last=1, ga=2)
