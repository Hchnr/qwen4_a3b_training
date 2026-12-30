import io
import json
import tarfile

import pytest

from tools.flash_next_b759_memory_timeline import GIB, analyze


def _entry(archive, name, content):
    blob = content.encode()
    item = tarfile.TarInfo(name)
    item.size = len(blob)
    archive.addfile(item, io.BytesIO(blob))


def _fixture(path, *, missing_rank=False):
    def memory(ts, current, anon, file, shmem):
        return {'wall_time_ns': ts, 'cgroup_memory_current_bytes': current * GIB,
                'cgroup_memory_stat': {'anon': anon * GIB, 'file': file * GIB, 'shmem': shmem * GIB,
                                       'active_file': 2 * GIB, 'inactive_file': GIB, 'unevictable': 0}}
    with tarfile.open(path, 'w:gz') as archive:
        rows = [memory(100, 10, 2, 6, 1), memory(200, 14, 5, 7, 3)]
        _entry(archive, 'peer/memory.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        for rank in range(7 if missing_rank else 8):
            event = {'phase': 'initialize_start', 'wall_time_ns': 101 + rank, 'pid': 'DO_NOT_OUTPUT'}
            _entry(archive, f'training/cpu_optimizer_events/rank_{rank:05d}.jsonl', json.dumps(event) + '\n')


def test_timeline_uses_nearest_node_local_sample_and_redacts(tmp_path):
    archive = tmp_path / 'node.tar.gz'
    _fixture(archive)
    report = analyze(archive)
    assert report['initialize_start_events'] == 8
    assert report['initialize_complete_events'] == report['bucket_update_start_events'] == 0
    assert report['at_first_init']['anon_gib'] == 2 and report['last_sample']['anon_gib'] == 5
    assert report['last_minus_first_gib']['shmem_gib'] == 2
    assert 'DO_NOT_OUTPUT' not in json.dumps(report)


def test_timeline_rejects_missing_rank_event_stream(tmp_path):
    archive = tmp_path / 'node.tar.gz'
    _fixture(archive, missing_rank=True)
    with pytest.raises(ValueError, match='eight optimizer'):
        analyze(archive)
