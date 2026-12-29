"""Two CPU ranks, each a real TP1 group, using pinned Megatron CE.

Run with the pinned Megatron checkout and project src on PYTHONPATH. This is
not a GPU/FSDP/TE test and does not establish performance or peak GPU memory.
"""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce


def worker(rank, init_file):
    from megatron.core.ops.loss.cross_entropy import vocab_parallel_cross_entropy
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    try:
        groups = [dist.new_group(ranks=[r], backend='gloo') for r in range(2)]
        class Language:
            config = SimpleNamespace(tensor_model_parallel_size=1)
            def compute_language_model_loss(self, labels, logits):
                target = labels.transpose(0, 1).contiguous()
                return vocab_parallel_cross_entropy(logits, target, tp_group=groups[rank]).transpose(0, 1).contiguous()
        lang = Language()
        for chunk in (1, 3, 12):
            torch.manual_seed(80 + rank)
            labels = torch.randint(0, 29, (1, 9))
            base = (torch.randn(9, 1, 29) * 4).to(torch.bfloat16)
            upstream = torch.tensor([[1., 0., 0.3, -0.7, 2., 0., 1., 0., 0.1]])
            reference_logits = base.clone().requires_grad_(True)
            candidate_logits = base.clone().requires_grad_(True)
            reference = lang.compute_language_model_loss(labels, reference_logits)
            candidate = chunked_native_ce(lang, labels, candidate_logits, chunk)
            torch.testing.assert_close(reference_logits, base, rtol=0, atol=0)
            torch.testing.assert_close(candidate_logits, base, rtol=0, atol=0)
            (reference * upstream).sum().backward()
            (candidate * upstream).sum().backward()
            torch.testing.assert_close(reference_logits, base, rtol=0, atol=0)
            torch.testing.assert_close(candidate_logits, base, rtol=0, atol=0)
            torch.testing.assert_close(reference, candidate, rtol=0, atol=0)
            torch.testing.assert_close(reference_logits.grad, candidate_logits.grad, rtol=0, atol=0)
        dist.barrier()
        print(f'GLOO_PINNED_NATIVE_TP1_RANK_{rank}_PASS', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    with tempfile.TemporaryDirectory(prefix='flash-native-ce-gloo-', dir='/tmp') as tmp:
        mp.spawn(worker, args=(str(Path(tmp) / 'rdzv'),), nprocs=2, join=True)
