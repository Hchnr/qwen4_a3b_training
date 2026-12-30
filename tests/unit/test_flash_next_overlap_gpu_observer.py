"""GPU-wide process counts detect a collision without PID namespace mapping."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


spec = importlib.util.spec_from_file_location(
    'flash_next_overlap_gpu_observer',
    Path(__file__).resolve().parents[2] / 'tools/flash_next_overlap_gpu_observer.py',
)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_parse_counts_deduplicates_pid_per_uuid():
    counts = guard.parse_counts('GPU-a, 123\nGPU-a, 123\nGPU-b, 456\n', ['GPU-a', 'GPU-b'])
    assert counts == {'GPU-a': 1, 'GPU-b': 1}
    with pytest.raises(ValueError):
        guard.parse_counts('GPU-unknown, 123\n', ['GPU-a'])
    with pytest.raises(ValueError):
        guard.parse_counts('GPU-a, 0\n', ['GPU-a'])


def test_collision_exits_observer_and_records_only_gpu_counts(tmp_path):
    observer = SimpleNamespace(query_gpu=lambda: [{'uuid': f'GPU-{i}'} for i in range(8)])
    original = observer.query_gpu
    events = tmp_path / 'collision.json'
    undo = guard.install(observer, events, query=lambda: 'GPU-2, 123\nGPU-2, 456\n')
    try:
        with pytest.raises(RuntimeError, match='more than one'):
            observer.query_gpu()
        event = json.loads(events.read_text())
        assert event['status'] == 'GPU_PROCESS_COLLISION' and event['counts'] == {'GPU-2': 2}
        assert set(event) == {'status', 'wall_time_ns', 'counts', 'scope'}
    finally:
        undo()
    assert observer.query_gpu is original


def test_zero_or_one_process_per_gpu_is_allowed(tmp_path):
    devices = [{'uuid': f'GPU-{i}'} for i in range(8)]
    observer = SimpleNamespace(query_gpu=lambda: devices)
    undo = guard.install(observer, tmp_path / 'collision.json', query=lambda: 'GPU-0, 123\nGPU-1, 456\n')
    try:
        assert observer.query_gpu() == devices
    finally:
        undo()
