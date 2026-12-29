"""CPU-only callback plumbing for the opt-in MFSDP order audit."""
from types import SimpleNamespace
import json
import pytest

pytest.importorskip('megatron.bridge')
from megatron.core.distributed.fsdp import mcore_adapter_v2
from qwen_sft.megatron import callbacks
from qwen_sft.megatron.callbacks import ActionTrainCallback


class Order:
    position = 0
    def __iter__(self):
        return iter([SimpleNamespace(module=SimpleNamespace(name='decoder.0', num_parameter_elements=314_572_800),
                                     kind=SimpleNamespace(name='PRE_FORWARD'))])


def test_opt_in_recorder_writes_once_and_default_is_noop(tmp_path, monkeypatch):
    class FakeFsdp:
        module = SimpleNamespace(context=SimpleNamespace(_recording_execution_order=False,
                                  prefetch_order=SimpleNamespace(name='RECORDED'), execution_order=Order()))
    monkeypatch.setattr(mcore_adapter_v2, 'FullyShardedDataParallelV2', FakeFsdp)
    monkeypatch.setattr(callbacks.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(callbacks.dist, 'get_world_size', lambda: 16)
    errors = []
    monkeypatch.setattr(callbacks, 'synchronize_order_errors', errors.append)
    context = SimpleNamespace(model=[FakeFsdp()])
    default = ActionTrainCallback(None, tmp_path / 'default', None, memory_diagnostic=True)
    default._write_fsdp_order_once(context, 1)
    assert not (tmp_path / 'default').exists() and not errors
    enabled = ActionTrainCallback(None, tmp_path / 'enabled', None, memory_diagnostic=True,
                                  flash_fsdp_order_audit=True)
    enabled._write_fsdp_order_once(context, 1)
    enabled._write_fsdp_order_once(context, 2)
    payload = json.loads((tmp_path / 'enabled/fsdp_execution_order/rank_00000.json').read_text())
    assert payload['events'][0]['parameter_elements'] == 314_572_800
    assert errors == [None]


def test_cannot_enable_without_fresh_memory_diagnostic(tmp_path):
    with pytest.raises(ValueError, match='requires a memory diagnostic'):
        ActionTrainCallback(None, tmp_path, None, flash_fsdp_order_audit=True)


def test_write_failure_is_collective_and_never_marks_success(tmp_path, monkeypatch):
    class FakeFsdp:
        module = SimpleNamespace(context=SimpleNamespace(_recording_execution_order=False,
                                  prefetch_order=SimpleNamespace(name='RECORDED'), execution_order=Order()))
    monkeypatch.setattr(mcore_adapter_v2, 'FullyShardedDataParallelV2', FakeFsdp)
    monkeypatch.setattr(callbacks.dist, 'get_rank', lambda: 10)
    monkeypatch.setattr(callbacks.dist, 'get_world_size', lambda: 16)
    def reject_failure(error):
        if error is not None:
            raise RuntimeError('all ranks rejected audit') from error
    monkeypatch.setattr(callbacks, 'synchronize_order_errors', reject_failure)
    directory = tmp_path / 'fsdp_execution_order'
    directory.mkdir()
    (directory / 'rank_00010.json').write_text('old')
    enabled = ActionTrainCallback(None, tmp_path, None, memory_diagnostic=True,
                                  flash_fsdp_order_audit=True)
    with pytest.raises(RuntimeError, match='all ranks rejected'):
        enabled._write_fsdp_order_once(SimpleNamespace(model=[FakeFsdp()]), 1)
    assert not enabled._flash_fsdp_order_written
    assert (directory / 'rank_00010.json').read_text() == 'old'
