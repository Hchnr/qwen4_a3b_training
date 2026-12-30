"""Opt-in CE uses the pinned Megatron backend and preserves its semantics."""
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
@pytest.mark.parametrize('autocast', [False, True])
def test_chunked_ce_matches_pinned_loss_and_gradients(tmp_path, autocast):
    from megatron.core.ops.loss.cross_entropy import _VocabParallelCrossEntropy
    from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce

    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rendezvous"}', rank=0, world_size=1)
    try:
        def native(labels, logits):
            target = labels.transpose(0, 1).contiguous()
            return _VocabParallelCrossEntropy.apply(logits, target, 0., dist.group.WORLD, None).transpose(0, 1).contiguous()
        language = SimpleNamespace(config=SimpleNamespace(tensor_model_parallel_size=1),
                                   compute_language_model_loss=native)
        gen = torch.Generator().manual_seed(129)
        initial = torch.randn((17, 2, 61), generator=gen).to(torch.bfloat16)
        labels = torch.randint(0, 61, (2, 17), generator=gen)
        labels[0, 1], labels[1, 3] = -100, 61
        upstream = torch.randn((17, 2), generator=gen).T  # non-contiguous
        def run(chunk):
            logits = initial.clone().requires_grad_()
            with torch.autocast(device_type='cpu', dtype=torch.bfloat16, enabled=autocast):
                loss = chunked_native_ce(language, labels, logits, 4) if chunk else native(labels, logits)
            gradient, = torch.autograd.grad(loss, logits, grad_outputs=upstream)
            return loss, gradient
        expected, observed = run(False), run(True)
        for a, b in zip(expected, observed, strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()
