"""Real Megatron BF16 output conversion must preserve loss/backward semantics."""
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch

pytest.importorskip('megatron.core')
from megatron.core.pipeline_parallel import utils as pipeline_utils
from megatron.core.transformer.module import Float16Module

from qwen_sft.megatron.flash_next.forward_step import flash_next_forward_step
from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts


def test_real_megatron_bf16_wrapper_output_reconstruction_keeps_gradients(monkeypatch):
    batch = SimpleNamespace(input_ids=torch.tensor([[1, 2, 3, 4]]), labels=torch.tensor([[2, 3, 4, 0]]),
                            loss_mask=torch.tensor([[0., 1., 1., 0.]]), lengths=SimpleNamespace(physical=4),
                            segment_lengths=(), position_ids=None, pixel_values=torch.ones(4, 8),
                            image_grid_thw=torch.tensor([[1, 2, 2]]))
    counts = batch_loss_counts(batch)
    packing = ModuleType('qwen_sft.megatron.packing')
    packing.action58_packed_seq_params = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, packing.__name__, packing)
    monkeypatch.setattr(pipeline_utils, 'is_pp_first_stage', lambda *_: True)
    monkeypatch.setattr(pipeline_utils, 'is_pp_last_stage', lambda *_: True)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.pg_collection = SimpleNamespace(pp=object())
        def forward(self, **_kwargs):
            loss = self.weight * torch.ones((1, 4), dtype=self.weight.dtype)
            return FlashNextLossOutput.create(loss, loss, (self.weight * 0,) * 13, counts.qsa)

    raw = Model()
    model = Float16Module(SimpleNamespace(fp16=False, bf16=True, virtual_pipeline_model_parallel_size=None), raw)
    converted = model()
    assert type(converted) is tuple and not isinstance(converted, FlashNextLossOutput)
    output, loss_fn = flash_next_forward_step(iter([batch]), model,
                                              update_buffer=SimpleNamespace(global_counts=counts))
    assert isinstance(output, FlashNextLossOutput)
    assert output.ce.dtype == torch.float32
    numerator, token_count, _ = loss_fn(output)
    assert token_count.item() == 2
    numerator.backward()
    assert raw.weight.grad.item() == pytest.approx(2.2, abs=0.02)


def test_malformed_plain_tuple_is_rejected_before_loss(monkeypatch):
    batch = SimpleNamespace(input_ids=torch.ones((1, 2), dtype=torch.int64), labels=torch.ones((1, 2), dtype=torch.int64),
                            lengths=SimpleNamespace(physical=2), segment_lengths=(), position_ids=None,
                            pixel_values=torch.empty(0), image_grid_thw=torch.empty(0))
    packing = ModuleType('qwen_sft.megatron.packing')
    packing.action58_packed_seq_params = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, packing.__name__, packing)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))
        def forward(self, **_kwargs):
            return (self.weight,) * 15 + (('invalid',) * 13,)
    with pytest.raises(TypeError, match='malformed'):
        flash_next_forward_step(iter([batch]), Model(), update_buffer=SimpleNamespace(global_counts=object()))
