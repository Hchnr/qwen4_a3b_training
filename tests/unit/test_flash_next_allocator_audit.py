import json
import pytest
import torch

from qwen_sft.megatron.flash_next.allocator_audit import AllocatorAudit


def stats(allocated, reserved, allocated_peak, reserved_peak, retries, ooms):
    return {'allocated_bytes.all.current': allocated, 'reserved_bytes.all.current': reserved,
            'allocated_bytes.all.peak': allocated_peak, 'reserved_bytes.all.peak': reserved_peak,
            'num_alloc_retries': retries, 'num_ooms': ooms}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_records_step_and_interstep_deltas_without_cuda_sync(tmp_path, monkeypatch):
    values = iter([stats(100, 200, 200, 300, 4, 1), stats(110, 200, 220, 300, 6, 1),
                   stats(90, 180, 220, 300, 7, 1), stats(95, 180, 100, 200, 2, 0)])
    ticks = iter([1, 2, 3, 4])
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *args, **kwargs: pytest.fail('extra CUDA synchronization'))
    audit = AllocatorAudit(tmp_path, rank=10, world_size=16, stats_fn=lambda: next(values),
                           clock_ns=lambda: next(ticks))
    audit.begin(1); audit.end(1, successful=True)
    audit.begin(2); audit.end(2, successful=False)
    events = read(audit.path)
    assert [e['event'] for e in events] == ['begin', 'end', 'begin', 'end']
    assert all(e['rank'] == 10 for e in events)
    assert events[0]['delta_since_previous_end'] is None
    assert events[1]['delta_since_step_begin']['num_alloc_retries'] == 2
    assert events[1]['delta_since_step_begin']['num_ooms'] == 0
    assert events[2]['delta_since_previous_end']['allocated_bytes.all.current'] == -20
    assert events[2]['delta_since_previous_end']['num_alloc_retries'] == 1
    assert events[3]['successful'] is False
    assert events[3]['delta_since_previous_end']['allocated_bytes.all.current'] == -15
    for key in ('allocated_bytes.all.peak', 'reserved_bytes.all.peak', 'num_alloc_retries', 'num_ooms'):
        assert key in events[3]['decreased_since_step_begin']
        assert events[3]['delta_since_step_begin'][key] is None
        assert key in events[3]['decreased_since_previous_end']
        assert events[3]['delta_since_previous_end'][key] is None


def test_rejects_incomplete_invalid_and_overwritten_traces(tmp_path):
    audit = AllocatorAudit(tmp_path, rank=0, world_size=2,
                           stats_fn=lambda: stats(1, 2, 3, 4, 0, 0), clock_ns=lambda: 1)
    with pytest.raises(RuntimeError, match='matching'):
        audit.end(1, successful=True)
    with pytest.raises(RuntimeError, match='sequential'):
        audit.begin(2)
    audit.begin(1)
    with pytest.raises(RuntimeError, match='sequential'):
        audit.begin(1)
    with pytest.raises(FileExistsError):
        AllocatorAudit(tmp_path, rank=0, world_size=2, stats_fn=lambda: {})
    bad = AllocatorAudit(tmp_path, rank=1, world_size=2, stats_fn=lambda: {})
    with pytest.raises(ValueError, match='missing or invalid'):
        bad.begin(1)
    assert read(bad.path) == []


def test_invalid_peak_or_counter_is_not_silently_accepted(tmp_path):
    audit = AllocatorAudit(tmp_path, rank=0, world_size=1,
                           stats_fn=lambda: stats(10, 20, 9, 30, 0, 0))
    with pytest.raises(ValueError, match='peak'):
        audit.begin(1)
    bad = AllocatorAudit(tmp_path, rank=1, world_size=2,
                         stats_fn=lambda: stats(1, 2, 3, 4, True, 0))
    with pytest.raises(ValueError, match='num_alloc_retries'):
        bad.begin(1)


def test_between_step_reset_remains_marked_even_after_counter_recovers(tmp_path):
    values = iter([stats(1, 2, 3, 4, 10, 0), stats(1, 2, 3, 4, 11, 0),
                   stats(1, 2, 3, 4, 2, 0), stats(1, 2, 3, 4, 12, 0)])
    audit = AllocatorAudit(tmp_path, rank=0, world_size=1, stats_fn=lambda: next(values))
    audit.begin(1); audit.end(1, successful=True)
    audit.begin(2); audit.end(2, successful=True)
    end = read(audit.path)[-1]
    assert end['delta_since_step_begin']['num_alloc_retries'] == 10
    assert end['delta_since_previous_end']['num_alloc_retries'] is None
    assert 'num_alloc_retries' in end['decreased_since_previous_end']
