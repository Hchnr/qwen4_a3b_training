"""Two-GPU NCCL/FSDP2 native CE gate; run only on explicitly allocated GPUs.

Uses two separate TP1 groups and one WORLD2 FSDP group, BF16 shared head,
native Megatron CE, real packed MTP shift and masked main/MTP losses. A tiny
model cannot establish the 180B recipe's capacity, correctness or throughput.
"""
import argparse
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from megatron.core.ops.loss.cross_entropy import vocab_parallel_cross_entropy

from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce
from qwen_sft.megatron.flash_next.mtp import shift_mtp_inputs
from qwen_sft.megatron.flash_next.loss_step import mtp_supervision_mask


class Language:
    config = SimpleNamespace(tensor_model_parallel_size=1)
    def __init__(self, group): self.group = group
    def compute_language_model_loss(self, labels, logits):
        target = labels.transpose(0, 1).contiguous()
        return vocab_parallel_cross_entropy(logits, target, tp_group=self.group).transpose(0, 1).contiguous()


def tensor_stats(a, b):
    x, y = a.float(), b.float()
    diff = (x - y).abs()
    return {'max_abs': float(diff.max()), 'mean_abs': float(diff.mean()),
            'reference_max_abs': float(x.abs().max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sequence', type=int, default=512)
    parser.add_argument('--vocab', type=int, default=65536)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--chunk', type=int, default=64)
    args = parser.parse_args()
    if (dist.is_initialized() or args.sequence < 8 or args.sequence % 4 or args.vocab < 8
            or min(args.hidden, args.chunk) < 1):
        raise ValueError('fresh process and valid test dimensions required')
    rank = int(os.environ['RANK'])
    if int(os.environ['WORLD_SIZE']) != 2 or int(os.environ['LOCAL_WORLD_SIZE']) != 2:
        raise ValueError('requires one explicitly allocated two-GPU node')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    try:
        groups = [dist.new_group(ranks=[r], backend='nccl') for r in range(2)]
        language = Language(groups[rank])
        torch.manual_seed(873)
        weight_cpu = torch.randn(args.vocab, args.hidden, dtype=torch.bfloat16) / 16
        torch.manual_seed(784 + rank)
        main_cpu = torch.randn(args.sequence, 1, args.hidden, dtype=torch.bfloat16)
        mtp_cpu = torch.randn(args.sequence, 1, args.hidden, dtype=torch.bfloat16)
        labels_cpu = torch.randint(args.vocab, (1, args.sequence), dtype=torch.int64)
        real = args.sequence * 3 // 4
        segments = (args.sequence // 4, args.sequence // 2, args.sequence // 4)
        valid = (segments[0], segments[1], 0)
        mask_cpu = torch.zeros((1, args.sequence)); mask_cpu[0, 1:real:2] = 1
        batch = SimpleNamespace(input_ids=torch.zeros((1, args.sequence), dtype=torch.long),
                                loss_mask=mask_cpu, lengths=SimpleNamespace(physical=real),
                                segment_lengths=segments)
        mtp_mask_cpu = mtp_supervision_mask(batch)
        shifted = shift_mtp_inputs(main_cpu[:, 0], labels_cpu[0], torch.ones(args.sequence),
                                   segments, valid_lengths=valid)

        def one(chunked):
            gc.collect(); torch.cuda.empty_cache(); dist.barrier()
            head = torch.nn.Linear(args.hidden, args.vocab, bias=False, dtype=torch.bfloat16, device=device)
            with torch.no_grad(): head.weight.copy_(weight_cpu.to(device))
            fully_shard(head, reshard_after_forward=False)
            main = main_cpu.to(device).requires_grad_(True)
            mtp = mtp_cpu.to(device).requires_grad_(True)
            labels = labels_cpu.to(device); mtp_labels = shifted.labels.unsqueeze(0).to(device)
            mask = mask_cpu.to(device); mtp_mask = mtp_mask_cpu.to(device)
            torch.cuda.synchronize(); dist.barrier()
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            main_logits, mtp_logits = head(main), head(mtp)
            ce = (chunked_native_ce(language, labels, main_logits, args.chunk) if chunked
                  else language.compute_language_model_loss(labels, main_logits))
            mtp_ce = (chunked_native_ce(language, mtp_labels, mtp_logits, args.chunk) if chunked
                      else language.compute_language_model_loss(mtp_labels, mtp_logits))
            total = (ce * mask).sum() + .1 * (mtp_ce * mtp_mask).sum()
            total.backward()
            torch.cuda.synchronize(); dist.barrier()
            memory = {'before_bytes': before, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                      'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
            weight_grad = head.weight.grad
            if hasattr(weight_grad, 'to_local'): weight_grad = weight_grad.to_local()
            output = {'ce': ce.detach().cpu(), 'mtp_ce': mtp_ce.detach().cpu(),
                      'total': total.detach().cpu(), 'main_grad': main.grad.cpu(),
                      'mtp_grad': mtp.grad.cpu(), 'weight_grad': weight_grad.detach().cpu(), 'memory': memory}
            del head, main, mtp, labels, mtp_labels, mask, mtp_mask, main_logits, mtp_logits, ce, mtp_ce, total
            torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache(); dist.barrier()
            return output

        baseline, candidate = one(False), one(True)
        comparisons = {}
        for key in ('ce', 'mtp_ce', 'total', 'main_grad', 'mtp_grad', 'weight_grad'):
            comparisons[key] = tensor_stats(baseline[key], candidate[key])
            tol = {'rtol': 0.02, 'atol': 0.002} if key.endswith('_grad') else {'rtol': 1e-5, 'atol': 1e-5}
            torch.testing.assert_close(baseline[key], candidate[key], **tol)
        report = {'rank': rank, 'world': 2, 'kind': 'TINY_FSDP2_NCCL_NOT_FULL_MODEL',
                  'sequence': args.sequence, 'vocab': args.vocab, 'chunk': args.chunk,
                  'baseline_memory': baseline['memory'], 'chunked_memory': candidate['memory'],
                  'comparisons': comparisons, 'status': 'PASS'}
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / f'rank{rank}.json'
        with path.open('x') as out: json.dump(report, out, indent=2); out.write('\n')
        dist.barrier()
        print(f'FSDP2_NCCL_CE_GATE_RANK_{rank}_PASS', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
