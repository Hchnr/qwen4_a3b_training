#!/usr/bin/env python3
"""CPU-only static-Dynamo probe of the actual opt-in Flash-Next chunked CE.

Two toy heads share a trainable projection.  CompileCounter executes FX graphs
eagerly; this is a graph/gradient contract probe, not an Inductor, GPU, Megatron
FSDP v2, real-data, 4K-vocabulary or throughput benchmark.
"""
import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import counters

from qwen_sft.megatron.flash_next import chunked_ce
from qwen_sft.megatron.compile import flash_next_eager_chunked_ce_boundary


class ToyDualHead(nn.Module):
    def __init__(self, chunk_rows, *, native_megatron=False):
        super().__init__()
        self.config = SimpleNamespace(tensor_model_parallel_size=1)
        self.projection = nn.Linear(16, 64, bias=False, dtype=torch.bfloat16)
        self.chunk_rows = chunk_rows
        self.native_megatron = native_megatron

    def compute_language_model_loss(self, labels, logits):
        if self.native_megatron:
            return _native_megatron_ce(logits, labels.transpose(0, 1).contiguous(),
                                       tp_group=dist.group.WORLD).transpose(0, 1).contiguous()
        return F.cross_entropy(logits[:, 0].float(), labels[0], reduction='none').unsqueeze(0)

    def forward(self, x, y, labels, next_labels, mask, next_mask):
        logits = self.projection(x)
        next_logits = self.projection(y)
        if self.chunk_rows:
            main = chunked_ce.chunked_native_ce(self, labels, logits, self.chunk_rows)
            mtp = chunked_ce.chunked_native_ce(self, next_labels, next_logits, self.chunk_rows)
        else:
            main = self.compute_language_model_loss(labels, logits)
            mtp = self.compute_language_model_loss(next_labels, next_logits)
        return (main * mask).sum() + 0.1 * (mtp * next_mask).sum()


def run_one(model, x, y, labels, next_labels, mask, next_mask):
    model.zero_grad(set_to_none=True)
    a = x.detach().clone().requires_grad_(True)
    b = y.detach().clone().requires_grad_(True)
    result = model(a, b, labels, next_labels, mask, next_mask)
    result.backward()
    return result.detach(), a.grad.detach().clone(), b.grad.detach().clone(), model.projection.weight.grad.detach().clone()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chunk-rows', type=int, default=8)
    parser.add_argument('--eager-ce-boundary', action='store_true',
                        help='isolate chunked CE as a single explicit eager region')
    parser.add_argument('--native-megatron', action='store_true',
                        help='use the pinned native Megatron CE with a single-rank CPU/Gloo TP group')
    args = parser.parse_args()
    rendezvous = None
    if args.native_megatron:
        global _native_megatron_ce
        from megatron.core.ops.loss.cross_entropy import vocab_parallel_cross_entropy as _native_megatron_ce
        rendezvous = tempfile.TemporaryDirectory(prefix='flash-static-ce-', dir='/tmp')
        dist.init_process_group('gloo', init_method=f'file://{Path(rendezvous.name) / "rdzv"}',
                                rank=0, world_size=1)
    torch.set_num_threads(1)
    torch.manual_seed(2201)
    eager = ToyDualHead(args.chunk_rows, native_megatron=args.native_megatron)
    traced = copy.deepcopy(eager)
    x = torch.randn(64, 1, 16, dtype=torch.bfloat16)
    y = torch.randn_like(x)
    labels = torch.randint(0, 64, (1, 64))
    mtp = torch.roll(labels, -1, dims=1)
    masks = [torch.arange(64).reshape(1, -1).remainder(3).eq(0),
             torch.arange(64).reshape(1, -1).remainder(5).eq(0),
             torch.arange(64).reshape(1, -1).remainder(3).eq(0)]
    torch._dynamo.reset()
    counters.clear()
    counter = CompileCounter()
    traced.compile(backend=counter, fullgraph=False, dynamic=False)
    rows = []
    original_ce = chunked_ce.chunked_native_ce
    boundary = flash_next_eager_chunked_ce_boundary() if args.eager_ce_boundary else nullcontext()
    with boundary:
        for index, mask in enumerate(masks):
            before = counter.frame_count
            expected = run_one(eager, x, y, labels, mtp, mask, torch.roll(mask, 1, dims=1))
            actual = run_one(traced, x, y, labels, mtp, mask, torch.roll(mask, 1, dims=1))
            for a, b in zip(expected, actual, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            rows.append({'case': index, 'new_fx_graphs': counter.frame_count - before,
                         'total_fx_graphs': counter.frame_count})
    assert chunked_ce.chunked_native_ce is original_ce
    print(json.dumps({'scope': 'CPU toy dual BF16 head and actual chunked CE wrapper',
                      'backend': 'CompileCounter eager FX; dynamic=False/fullgraph=False',
                      'chunk_rows': args.chunk_rows, 'eager_ce_boundary': args.eager_ce_boundary,
                      'native_megatron': args.native_megatron, 'cases': rows,
                      'graph_breaks': dict(counters['graph_break']),
                      'outputs_and_gradients_bitwise_equal_to_eager': True,
                      'limitations': 'Toy heads, WORLD1 only; no real FSDP/QSA, GPU, Inductor, or throughput.'}, indent=2))
    if rendezvous is not None:
        dist.destroy_process_group()
        rendezvous.cleanup()


if __name__ == '__main__':
    main()
