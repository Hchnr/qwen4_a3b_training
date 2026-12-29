"""Two-rank CPU collective-order simulation; not an FSDP GPU test."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F

from qwen_sft.megatron.flash_next.loss_step import mtp_supervision_mask
from qwen_sft.megatron.flash_next.supervised_heads import prepare_selections, project_masked_losses


class CollectiveHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(11, 5))
        self.events = []

    def forward(self, hidden):
        call = len([e for e in self.events if e.startswith('forward')])
        self.events.append(f'forward{call}')
        sentinel = torch.tensor([1.])
        dist.all_reduce(sentinel)
        assert sentinel.item() == 2
        out = F.linear(hidden, self.weight)
        def on_backward(grad):
            self.events.append(f'backward{call}')
            sentinel = torch.tensor([1.])
            dist.all_reduce(sentinel)
            assert sentinel.item() == 2
            return grad
        out.register_hook(on_backward)
        return out

    def compute_language_model_loss(self, labels, logits):
        return F.cross_entropy(logits[:, 0].float(), labels[0], reduction='none').unsqueeze(0)


def _project(model, hidden, weight, gather):
    return model(hidden)


def _worker(rank, init_file):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + init_file, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        torch.manual_seed(221)
        first, second = CollectiveHead(), CollectiveHead()
        second.load_state_dict(first.state_dict())
        mask = torch.tensor([[1., 1., 1., 1., 1., 1., 1., 1.]]) if rank == 0 else torch.zeros((1, 8))
        batch = SimpleNamespace(input_ids=torch.zeros((1, 8), dtype=torch.long), loss_mask=mask,
                                lengths=SimpleNamespace(physical=8), segment_lengths=(4, 4))
        mtp_mask = mtp_supervision_mask(batch).bool()
        labels = torch.randint(0, 11, (1, 8))
        hidden = [torch.randn(8, 1, 5, requires_grad=True) for _ in range(2)]
        other_hidden = [x.detach().clone().requires_grad_() for x in hidden]
        selections = prepare_selections(batch, slots=5, device='cpu')
        if rank == 0:
            assert selections['main'] is None and selections['mtp'] is None
        else:
            assert selections['main'].count == selections['mtp'].count == 0
        for model, inputs, choices in ((first, hidden, (None, None)),
                                       (second, other_hidden, (selections['main'], selections['mtp']))):
            a = project_masked_losses(model, inputs[0], labels, choices[0], project_logits=_project)
            b = project_masked_losses(model, inputs[1], labels, choices[1], project_logits=_project)
            (a.masked_fill(~mask.bool(), 0).sum() / 8 + b.masked_fill(~mtp_mask, 0).sum() / 6).backward()
        assert first.events == second.events == ['forward0', 'forward1', 'backward1', 'backward0']
        events = [None, None]
        dist.all_gather_object(events, second.events)
        assert events[0] == events[1]
        torch.testing.assert_close(second.weight.grad, first.weight.grad, rtol=1e-6, atol=1e-6)
        for actual, expected in zip(other_hidden, hidden, strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-6, atol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='requires Gloo')
def test_empty_local_and_dense_fallback_keep_collective_call_order(tmp_path):
    mp.spawn(_worker, args=(str(Path(tmp_path) / 'init'),), nprocs=2, join=True)
