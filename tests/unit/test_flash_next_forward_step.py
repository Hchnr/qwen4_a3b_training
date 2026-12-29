from types import SimpleNamespace
from types import ModuleType
import sys

import pytest
import torch

from qwen_sft.megatron.flash_next.forward_step import flash_next_forward_step
from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts


def test_forward_step_passes_multimodal_inputs_and_uses_staged_counts(monkeypatch):
    batch = SimpleNamespace(input_ids=torch.tensor([[1, 2, 3, 4]]), labels=torch.tensor([[2, 3, 4, 0]]),
                            loss_mask=torch.tensor([[0., 1., 1., 0.]]), lengths=SimpleNamespace(physical=4),
                            segment_lengths=(), position_ids=None, pixel_values=torch.ones(4, 8),
                            image_grid_thw=torch.tensor([[1, 2, 2]]))
    counts = batch_loss_counts(batch)
    buffer = SimpleNamespace(global_counts=counts)
    packing = ModuleType('qwen_sft.megatron.packing')
    packing.action58_packed_seq_params = lambda ids, lengths, retain_host_offsets: (tuple(ids.shape), lengths)
    monkeypatch.setitem(sys.modules, packing.__name__, packing)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))
        def forward(self, *, input_ids, labels, pixel_values, image_grid_thw, flash_metadata, packed_seq_params):
            assert input_ids.shape == labels.shape == (1, 4)
            assert pixel_values.dtype == torch.bfloat16 and image_grid_thw.tolist() == [[1, 2, 2]]
            assert flash_metadata == {'segment_lengths': (4,), 'valid_lengths': (4,)}
            assert packed_seq_params == ((1, 4), (4,))
            return FlashNextLossOutput.create(self.weight * torch.ones_like(input_ids, dtype=torch.float32),
                                       self.weight * torch.ones_like(input_ids, dtype=torch.float32),
                                       (self.weight * 0,) * 13, counts.qsa)
    model = Model()
    reports, aux = [], []
    output, loss_fn = flash_next_forward_step(iter([batch]), model, update_buffer=buffer,
                                              loss_reports=reports, auxiliary_reports=aux)
    numerator, count, logs = loss_fn(output)
    assert count.item() == 2 and logs['lm loss'].tolist() == [2., 2.]
    assert len(reports) == len(aux) == 1
    numerator.backward()
    assert model.weight.grad.item() == pytest.approx(2.2)
    with pytest.raises(RuntimeError, match='staged'):
        flash_next_forward_step(iter([batch]), model, update_buffer=SimpleNamespace(global_counts=None))
    observed = []
    runtime = SimpleNamespace(update_buffer=buffer,
                              flash_mfu_audit=SimpleNamespace(active=True,
                                                              observe=lambda batch, result: observed.append((batch, result))))
    output, loss_fn = flash_next_forward_step(iter([batch]), model, runtime=runtime)
    assert loss_fn(output)[1].item() == 2
    assert observed == [(batch, output)]
    with pytest.raises(RuntimeError, match='initialized'):
        flash_next_forward_step(iter([batch]), model, runtime=SimpleNamespace(update_buffer=None))
    with pytest.raises(ValueError, match='exactly one'):
        flash_next_forward_step(iter([batch]), model, runtime=runtime, update_buffer=buffer)


@pytest.mark.parametrize('segments', [(4, 2), ()])
def test_forward_step_forwards_packed_metadata_and_positions(monkeypatch, segments):
    batch = SimpleNamespace(input_ids=torch.tensor([[1, 2, 3, 4, 0, 0]]),
                            labels=torch.tensor([[2, 3, 4, 0, 0, 0]]),
                            loss_mask=torch.tensor([[0., 1., 1., 0., 0., 0.]]),
                            lengths=SimpleNamespace(physical=4), segment_lengths=segments,
                            position_ids=torch.zeros((3, 1, 6), dtype=torch.int64),
                            pixel_values=torch.ones(4, 8), image_grid_thw=torch.tensor([[1, 2, 2]]))
    counts = batch_loss_counts(batch)
    packing = ModuleType('qwen_sft.megatron.packing')
    packing.action58_packed_seq_params = lambda ids, lengths, retain_host_offsets: (
        tuple(ids.shape), lengths, retain_host_offsets)
    monkeypatch.setitem(sys.modules, packing.__name__, packing)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))
        def forward(self, **kwargs):
            assert kwargs['flash_metadata'] == {'segment_lengths': (4, 2), 'valid_lengths': (4, 0)}
            assert kwargs['packed_seq_params'] == ((1, 6), (4, 2), True)
            assert kwargs['position_ids'].shape == (3, 1, 6)
            loss = self.weight * torch.ones((1, 6))
            return FlashNextLossOutput.create(loss, loss, (self.weight * 0,) * 13, counts.qsa)
    output, loss_fn = flash_next_forward_step(iter([batch]), Model(),
                                              update_buffer=SimpleNamespace(global_counts=counts),
                                              packed_gdn_metadata=True)
    assert loss_fn(output)[1].item() == 2


def test_forward_step_passes_separate_fixed_main_and_mtp_selections(monkeypatch):
    batch = SimpleNamespace(input_ids=torch.tensor([[1, 2, 3, 4, 0, 0]]),
                            labels=torch.tensor([[2, 3, 4, 0, 0, 0]]),
                            loss_mask=torch.tensor([[0., 1., 0., 1., 0., 0.]]),
                            lengths=SimpleNamespace(physical=4), segment_lengths=(2, 2, 2),
                            position_ids=None, pixel_values=torch.ones(4, 8), image_grid_thw=torch.tensor([[1, 2, 2]]))
    counts = batch_loss_counts(batch)
    packing = ModuleType('qwen_sft.megatron.packing')
    packing.action58_packed_seq_params = lambda ids, lengths, retain_host_offsets: None
    monkeypatch.setitem(sys.modules, packing.__name__, packing)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))
        def forward(self, **kwargs):
            metadata = kwargs['flash_metadata']
            assert metadata['segment_lengths'] == (2, 2, 2)
            assert metadata['valid_lengths'] == (2, 2, 0)
            assert metadata['supervised_heads']['main'].indices.tolist() == [1, 3, 0]
            assert metadata['supervised_heads']['main'].count == 2
            assert metadata['supervised_heads']['mtp'].indices.tolist() == [0, 2, 0]
            assert metadata['supervised_heads']['mtp'].count == 2
            loss = self.weight * torch.ones((1, 6))
            return FlashNextLossOutput.create(loss, loss, (self.weight * 0,) * 13, counts.qsa)
    auxiliary_reports = []
    output, loss_fn = flash_next_forward_step(iter([batch]), Model(),
                                              update_buffer=SimpleNamespace(global_counts=counts),
                                              supervised_head_slots=3, auxiliary_reports=auxiliary_reports)
    assert loss_fn(output)[1].item() == 2
    assert auxiliary_reports[0]['head_execution'] == {
        'main': {'mode': 'fixed_slots', 'projected_rows': 3, 'supervised_rows': 2, 'useful_rows': 2},
        'mtp': {'mode': 'fixed_slots', 'projected_rows': 3, 'supervised_rows': 2, 'useful_rows': 2}}
