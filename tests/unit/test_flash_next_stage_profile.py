import json
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.flash_next.stage_profile import StageProfiler
from qwen_sft.megatron.flash_next.update_batch import UpdateBatchBuffer


class Loader:
    grad_accumulation = 2

    def __init__(self):
        self.pending = []
        self.iteration = 0
        self.batches = [SimpleNamespace(input_ids=torch.zeros((1, 4), dtype=torch.long),
                        loss_mask=torch.tensor([[0, 1, 1, 0.]]),
                        lengths=SimpleNamespace(physical=3), segment_lengths=(3, 1),
                        pixel_values=torch.ones((2, 3)), image_grid_thw=torch.tensor([[1, 1, 2]]))
                        for _ in range(2)]

    def __next__(self):
        value = self.batches[len(self.pending)]
        self.pending.append(value)
        return value

    def abort(self):
        self.pending.clear()

    def commit(self):
        self.pending.clear()
        self.iteration += 1


def test_profile_env_is_opt_in_and_refuses_ambiguous_output(monkeypatch, tmp_path):
    monkeypatch.delenv('QWEN_FLASH_STAGE_PROFILE_DIR', raising=False)
    monkeypatch.delenv('QWEN_FLASH_STAGE_PROFILE_WINDOW', raising=False)
    assert StageProfiler.from_environment() is None
    monkeypatch.setenv('QWEN_FLASH_STAGE_PROFILE_DIR', str(tmp_path))
    with pytest.raises(ValueError, match='both'):
        StageProfiler.from_environment()
    monkeypatch.setenv('QWEN_FLASH_STAGE_PROFILE_WINDOW', '1:3')
    monkeypatch.setenv('RANK', '4')
    p = StageProfiler.from_environment()
    assert p.path.name == 'stage-rank-00004.jsonl'
    with pytest.raises(FileExistsError):
        StageProfiler.from_environment()
    p.close()


def test_profile_records_cpu_boundaries_without_extra_collectives(monkeypatch, tmp_path):
    monkeypatch.setenv('QWEN_FLASH_STAGE_PROFILE_DIR', str(tmp_path))
    monkeypatch.setenv('QWEN_FLASH_STAGE_PROFILE_WINDOW', '1:1')
    monkeypatch.setenv('RANK', '0')
    calls = []
    monkeypatch.setattr('qwen_sft.megatron.flash_next.update_batch.dist.is_initialized', lambda: True)
    monkeypatch.setattr('qwen_sft.megatron.flash_next.update_batch.dist.all_reduce',
                        lambda vector, **kwargs: calls.append((vector.clone(), kwargs)))
    loader = Loader()
    buffer = UpdateBatchBuffer(loader, accumulation=2, dp_group=None, reduction_device='cpu', trunk_qsa_layers=1)
    count = buffer.begin_update()
    assert count.ce == 4 and count.mtp == 4
    assert next(buffer) is loader.batches[0]
    assert next(buffer) is loader.batches[1]
    loader.commit()
    buffer.finish_update()
    assert len(calls) == 1
    record = json.loads(buffer._stage_profile.path.read_text())
    assert record['rank'] == 0 and record['iteration'] == 1 and record['schema'] == 1
    assert record['started_ns'] <= record['reduce_started_ns'] <= record['reduce_returned_ns']
    assert record['reduce_returned_ns'] <= record['host_result_ns'] <= record['staging_finished_ns']
    assert record['staging_finished_ns'] <= record['finished_ns']
    for sample in record['microbatches']:
        assert record['started_ns'] <= sample['fetch_started_ns'] <= sample['fetch_finished_ns']
        assert sample['fetch_finished_ns'] <= sample['validation_finished_ns'] <= sample['count_finished_ns']
        assert record['staging_finished_ns'] <= sample['consumed_ns'] <= record['finished_ns']
    # Outside the window no further record is emitted.
    buffer.begin_update()
    next(buffer); next(buffer)
    loader.commit(); buffer.finish_update()
    assert len(buffer._stage_profile.path.read_text().splitlines()) == 1
    buffer._stage_profile.close()


def test_profile_keeps_data_order_counts_and_loader_commit(monkeypatch, tmp_path):
    monkeypatch.delenv('QWEN_FLASH_STAGE_PROFILE_DIR', raising=False)
    monkeypatch.delenv('QWEN_FLASH_STAGE_PROFILE_WINDOW', raising=False)
    baseline_loader = Loader()
    baseline = UpdateBatchBuffer(baseline_loader, accumulation=2, dp_group=None,
                                 reduction_device='cpu', trunk_qsa_layers=1)
    baseline_counts = baseline.begin_update()
    baseline_data = [(b.input_ids.clone(), b.loss_mask.clone()) for b in (next(baseline), next(baseline))]
    baseline_loader.commit(); baseline.finish_update()

    monkeypatch.setenv('QWEN_FLASH_STAGE_PROFILE_DIR', str(tmp_path))
    monkeypatch.setenv('QWEN_FLASH_STAGE_PROFILE_WINDOW', '1:1')
    monkeypatch.setenv('RANK', '0')
    measured_loader = Loader()
    measured = UpdateBatchBuffer(measured_loader, accumulation=2, dp_group=None,
                                 reduction_device='cpu', trunk_qsa_layers=1)
    assert measured.begin_update() == baseline_counts
    for (ids, mask), item in zip(baseline_data, (next(measured), next(measured)), strict=True):
        torch.testing.assert_close(item.input_ids, ids)
        torch.testing.assert_close(item.loss_mask, mask)
    measured_loader.commit(); measured.finish_update()
    assert baseline_loader.iteration == measured_loader.iteration == 1
    assert len(measured._stage_profile.path.read_text().splitlines()) == 1
    measured._stage_profile.close()
