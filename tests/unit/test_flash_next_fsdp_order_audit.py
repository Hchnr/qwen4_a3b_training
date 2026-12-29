from pathlib import Path
from types import SimpleNamespace
import json
import pytest

from qwen_sft.megatron.flash_next.fsdp_order_audit import snapshot_recorded_order, write_recorded_order


class Order:
    def __init__(self):
        self.position = 0
        self.items = [SimpleNamespace(module=SimpleNamespace(name='decoder.0', num_parameter_elements=314_572_800),
                                      kind=SimpleNamespace(name='PRE_FORWARD')),
                      SimpleNamespace(module=SimpleNamespace(name='', num_parameter_elements=1_271_398_400),
                                      kind=SimpleNamespace(name='PRE_BACKWARD'))]
    def __iter__(self):
        return iter(self.items)


def recorded():
    return SimpleNamespace(_recording_execution_order=False, prefetch_order=SimpleNamespace(name='RECORDED'),
                           execution_order=Order())


def test_snapshots_metadata_without_moving_cursor(tmp_path: Path):
    context = recorded()
    result = snapshot_recorded_order(context, rank=0, world_size=16, iteration=1)
    assert result['cursor'] == context.execution_order.position == 0
    assert [e['name'] for e in result['events']] == ['decoder.0', '']
    assert result['events'][1]['parameter_elements'] == 1_271_398_400
    path = write_recorded_order(context, tmp_path, rank=0, world_size=16, iteration=1)
    assert json.loads(path.read_text()) == result
    with pytest.raises(FileExistsError):
        write_recorded_order(context, tmp_path, rank=0, world_size=16, iteration=1)
    rank10 = write_recorded_order(context, tmp_path, rank=10, world_size=16, iteration=1)
    assert json.loads(rank10.read_text())['rank'] == 10
    assert json.loads(rank10.read_text())['events'][1]['name'] == ''


def test_rejects_unrecorded_or_incomplete_context():
    context = recorded()
    context._recording_execution_order = True
    with pytest.raises(RuntimeError, match='not yet finalized'):
        snapshot_recorded_order(context, rank=0, world_size=16, iteration=1)
    context._recording_execution_order = False
    context.execution_order.items = []
    with pytest.raises(RuntimeError, match='empty'):
        snapshot_recorded_order(context, rank=0, world_size=16, iteration=1)
    with pytest.raises(ValueError, match='first fresh'):
        snapshot_recorded_order(recorded(), rank=0, world_size=16, iteration=2)
