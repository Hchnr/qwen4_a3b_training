"""Pinned BF16 TP1 output-head/CE recomputation numerical and observer contract."""
import gc
import os
import weakref
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytestmark = pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')


@pytest.fixture
def group(tmp_path):
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1,
                            timeout=timedelta(seconds=20))
    yield
    dist.destroy_process_group()


def _run(seed, candidate, monkeypatch):
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.ops.loss.cross_entropy import _VocabParallelCrossEntropy
    from qwen_sft.megatron.flash_next import vl_model
    from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce
    from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward, record_heads
    from qwen_sft.megatron.flash_next.mtp import shift_mtp_inputs

    class Language(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = ModelParallelConfig(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                use_cpu_initialization=True, params_dtype=torch.bfloat16, bf16=True,
                gradient_accumulation_fusion=False)
            self.lm_head_can_emit_fp32 = False
            self.output_layer = ColumnParallelLinear(19, 103, config=self.config, init_method=torch.nn.init.normal_,
                bias=False, gather_output=False, tp_group=dist.group.WORLD,
                pg_collection=SimpleNamespace(gtp_remat=None))
            self.refs = []
        def _scale_logits(self, logits):
            return logits
        def compute_language_model_loss(self, labels, logits):
            return _VocabParallelCrossEntropy.apply(logits, labels.T.contiguous(), 0., dist.group.WORLD, None).T.contiguous()

    torch.manual_seed(seed)
    model = Language()
    master = torch.nn.Parameter(model.output_layer.weight.detach().float().clone())
    optimizer = torch.optim.AdamW([master], lr=.001, weight_decay=.01, foreach=False)
    audit = FlashRuntimeAudit('/tmp', 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=lambda: 1.)
    audit.begin(1)
    original = vl_model._project_logits
    def observed(*args):
        result = original(*args)
        model.refs.append(weakref.ref(result))
        return result
    monkeypatch.setattr(vl_model, '_project_logits', observed)
    snapshots, lifetimes, calls = [], [], []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        main = torch.randn(17, 1, 19, dtype=torch.bfloat16, requires_grad=True)
        mtp = torch.randn(17, 1, 19, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, 103, (1, 17)); labels[0, 1] = -100; labels[0, 2] = 103
        mask = torch.tensor([[1,0,0,1,1,1,0,0,1,0,1,1,1,0,1,1,1]], dtype=torch.bool)
        shifted = shift_mtp_inputs(main[:, 0], labels[0], mask[0], (8, 9), valid_lengths=(7, 9))
        with capture_forward(audit):
            if candidate:
                ce = vl_model._checkpoint_head_ce(model, main, labels, 64, 'main')
                mtp_ce = vl_model._checkpoint_head_ce(model, mtp, shifted.labels.unsqueeze(0), 64, 'mtp')
            else:
                l1 = observed(model, main, None, None); l2 = observed(model, mtp, None, None)
                record_heads(main, mtp, l1, l2)
                ce = chunked_native_ce(model, labels, l1, 64)
                mtp_ce = chunked_native_ce(model, shifted.labels.unsqueeze(0), l2, 64)
                del l1, l2
            gc.collect(); lifetimes.append([ref() is not None for ref in model.refs])
            loss = ce.masked_fill(~mask, 0).sum() + .1 * mtp_ce.masked_fill(~shifted.loss_mask.unsqueeze(0), 0).sum()
            loss = loss + main.float().square().sum() * .001 + mtp.float().square().sum() * .002
            # Deliberately retain audit capture during backward to detect replay duplication.
            loss.backward()
        calls.append(len(model.refs))
        grads = [x.grad.detach().clone() for x in (main, mtp, model.output_layer.weight)]
        master.grad = model.output_layer.weight.grad.float().clone()
        optimizer.step()
        with torch.no_grad(): model.output_layer.weight.copy_(master)
        snapshots.append((ce.detach().clone(), mtp_ce.detach().clone(), grads,
                          model.output_layer.weight.detach().clone(),
                          {k: v.detach().clone() for k, v in optimizer.state[master].items()}))
        model.refs.clear()
    assert len(audit.heads) == 2 and audit._partial_head is None
    return snapshots, lifetimes, calls, audit.heads


def test_head_checkpoint_pinned_two_steps_and_audit(group, monkeypatch):
    with monkeypatch.context() as patch:
        a = _run(729, False, patch)
    with monkeypatch.context() as patch:
        b = _run(729, True, patch)
    assert a[3] == b[3]
    assert a[1] == [[True, True], [True, True]]
    assert b[1] == [[False, False], [False, False]]
    assert a[2] == [2, 2] and b[2] == [4, 4]
    for left, right in zip(a[0], b[0], strict=True):
        for i in (0, 1, 3): torch.testing.assert_close(left[i], right[i], rtol=0, atol=0, equal_nan=True)
        for x, y in zip(left[2], right[2], strict=True): torch.testing.assert_close(x, y, rtol=0, atol=0)
        for key in left[4]: torch.testing.assert_close(left[4][key], right[4][key], rtol=0, atol=0)
