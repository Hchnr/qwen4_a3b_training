import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.flash_next.update_batch import LossCounts


spec = importlib.util.spec_from_file_location(
    'flash_next_ga_data_audit', Path(__file__).resolve().parents[2] / 'tools/flash_next_ga_data_audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Loader:
    def __init__(self, ga):
        self.grad_accumulation = ga
        self.iteration = 0
        self.pending = []
        self.slot = 0

    def __next__(self):
        n = self.slot
        self.slot += 1
        record = SimpleNamespace(to_record=lambda: {'slot': n})
        self.pending.append(record)
        return SimpleNamespace(input_ids=torch.tensor([[n]]), labels=torch.tensor([[n + 1]]),
            loss_mask=torch.ones(1, 1), pixel_values=torch.tensor([[n + 1.]]),
            image_grid_thw=torch.tensor([[1, 1, 1]]), segment_lengths=(1,),
            lengths=SimpleNamespace(physical=1))

    def commit_update(self, iteration):
        assert len(self.pending) == self.grad_accumulation
        self.pending.clear()
        self.iteration = iteration

    def abort(self):
        self.pending.clear()


@pytest.fixture
def fake_data(monkeypatch):
    current = {'ga': 1}
    monkeypatch.setattr(audit, 'load_run_settings', lambda path: SimpleNamespace(
        gradient_accumulation=lambda dp: current['ga']))
    monkeypatch.setattr(audit, 'LoaderRuntime', lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(audit, 'build_action58_loader', lambda *a, **kw: Loader(current['ga']))
    monkeypatch.setattr(audit, 'batch_loss_counts', lambda *a, **kw: LossCounts(1, 1, (1,) * 13))
    monkeypatch.setattr('qwen_sft.megatron.flash_next.update_batch.batch_loss_counts',
                        lambda *a, **kw: LossCounts(1, 1, (1,) * 13))
    monkeypatch.setattr(audit.dist, 'is_initialized', lambda: False)
    monkeypatch.setattr(audit.dist, 'all_reduce', lambda *a, **kw: None)
    return current


def test_prefix_and_global_counts_across_ga(fake_data, tmp_path):
    baseline = audit.audit_one(Path('dummy'), 1, tmp_path / 'ga1', None)
    for ga in (2, 4, 8, 16):
        fake_data['ga'] = ga
        prefix = audit.audit_one(Path('dummy'), ga, tmp_path / f'ga{ga}', baseline)
        assert prefix == baseline
        records = [json.loads(line) for line in (tmp_path / f'ga{ga}').read_text().splitlines()]
        assert len(records) == 16 // ga
        assert all(row['global_counts'] == [ga] * 15 for row in records)


def test_prefix_corruption_and_existing_output_fail_closed(fake_data, tmp_path):
    baseline = audit.audit_one(Path('dummy'), 1, tmp_path / 'ga1', None)
    baseline[0]['pixels'] = 'corrupt'
    fake_data['ga'] = 2
    with pytest.raises(AssertionError, match='prefix differs'):
        audit.audit_one(Path('dummy'), 2, tmp_path / 'ga2', baseline)
    with pytest.raises(FileExistsError):
        audit.audit_one(Path('dummy'), 2, tmp_path / 'ga2', None)


def test_global_denominator_mismatch_fails_closed(fake_data, tmp_path, monkeypatch):
    def corrupt_sum(value, **kwargs):
        value[0] += 1
    monkeypatch.setattr(audit.dist, 'all_reduce', corrupt_sum)
    with pytest.raises(AssertionError, match='global counts differ'):
        audit.audit_one(Path('dummy'), 1, tmp_path / 'bad', None)
