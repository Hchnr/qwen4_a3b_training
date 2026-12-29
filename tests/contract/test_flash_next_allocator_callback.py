"""CPU-only allocator callback boundary and skip-path contract."""
import json
from types import SimpleNamespace
import pytest
import torch

pytest.importorskip('megatron.bridge')
from qwen_sft.megatron.callbacks import ActionTrainCallback
from qwen_sft.megatron.flash_next.allocator_audit import AllocatorAudit


def _stats():
    return {'allocated_bytes.all.current': 10, 'reserved_bytes.all.current': 20,
            'allocated_bytes.all.peak': 10, 'reserved_bytes.all.peak': 20,
            'num_alloc_retries': 0, 'num_ooms': 0}


def test_callback_logs_step_boundaries_and_marks_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *args, **kwargs: pytest.fail('extra CUDA sync'))
    calls = []
    loader = SimpleNamespace(abort=lambda: calls.append('abort'))
    callback = ActionTrainCallback(SimpleNamespace(loader=loader), tmp_path, None,
                                   memory_diagnostic=True, flash_cuda_allocator_audit=True)
    audit = AllocatorAudit(tmp_path, rank=0, world_size=1, stats_fn=_stats)
    callback._cuda_allocator_audit = audit
    context = SimpleNamespace(train_state=SimpleNamespace(iteration=0),
                              optimizer=SimpleNamespace(param_groups=[{'lr': 1e-5}]),
                              skipped_iter=True, loss_dict=None)
    callback.on_train_step_start(context)
    with pytest.raises(RuntimeError, match='failed to complete'):
        callback.on_train_step_end(context)
    events = [json.loads(line) for line in audit.path.read_text().splitlines()]
    assert [e['event'] for e in events] == ['begin', 'end']
    assert events[1]['successful'] is False and calls == ['abort']


def test_allocator_audit_requires_memory_diagnostic(tmp_path):
    with pytest.raises(ValueError, match='requires a memory diagnostic'):
        ActionTrainCallback(None, tmp_path, None, flash_cuda_allocator_audit=True)
