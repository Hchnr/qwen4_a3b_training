"""Quantify full 4K vocab loss and gradient differences on one GPU.

All positions use the same inputs, labels and explicit upstream gradient.
The reference gradient is copied to CPU; this process does not measure peaks.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from flash_chunked_ce_fullshape_gpu import Language, digest_tensor
from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce


def compare(a, b, *, chunk=32, relative_floor=1e-12):
    if a.shape != b.shape:
        raise ValueError('comparison shape differs')
    max_abs = sum_abs = max_rel = sum_rel = sum_square = ref_square = 0.
    diff_count = total = 0
    for start in range(0, a.shape[0], chunk):
        x = a[start:start + chunk].float()
        y = b[start:start + chunk].detach().cpu().float()
        if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
            raise ValueError('non-finite comparison tensor')
        d = (x - y).abs()
        relative = d / x.abs().clamp_min(relative_floor)
        max_abs = max(max_abs, float(d.max()))
        max_rel = max(max_rel, float(relative.max()))
        sum_abs += float(d.sum(dtype=torch.float64))
        sum_rel += float(relative.sum(dtype=torch.float64))
        sum_square += float((d.double() ** 2).sum())
        ref_square += float((x.double() ** 2).sum())
        diff_count += int(torch.count_nonzero(d))
        total += d.numel()
    return {'elements': total, 'different_elements': diff_count, 'different_fraction': diff_count / total,
            'max_abs': max_abs, 'mean_abs': sum_abs / total, 'max_relative': max_rel,
            'mean_relative': sum_rel / total, 'relative_floor': relative_floor,
            'relative_l2': (sum_square / ref_square) ** .5 if ref_square else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--chunk', type=int, default=64)
    parser.add_argument('--seq', type=int, default=4096)
    parser.add_argument('--vocab', type=int, default=248320)
    parser.add_argument('--port', type=int, default=39684)
    args = parser.parse_args()
    if args.output.exists() or args.seq < 1 or args.vocab < 2 or args.chunk < 1 or torch.cuda.device_count() != 1:
        raise ValueError('new output, valid dimensions and one selected GPU required')
    device = torch.device('cuda', 0); torch.cuda.set_device(device)
    dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{args.port}',
                            rank=0, world_size=1, device_id=device)
    try:
        torch.manual_seed(33221)
        logits = torch.randn((args.seq, 1, args.vocab), device=device, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(args.vocab, (1, args.seq), device=device, dtype=torch.int64)
        upstream = (1.0 + 0.2 * torch.sin(torch.arange(args.seq, device=device, dtype=torch.float32) / 9)).unsqueeze(0)
        identities = {'logits': digest_tensor(logits), 'labels': digest_tensor(labels),
                      'upstream_gradient': digest_tensor(upstream)}
        lang = Language()
        ref_loss = lang.compute_language_model_loss(labels, logits)
        ref_loss.backward(upstream)
        baseline_loss = ref_loss.detach().cpu().transpose(0, 1).contiguous()
        baseline_grad = logits.grad.detach().cpu()
        logits.grad = None
        del ref_loss
        candidate_loss = chunked_native_ce(lang, labels, logits, args.chunk)
        candidate_loss.backward(upstream)
        if digest_tensor(logits) != identities['logits']:
            raise ValueError('CE mutated the original BF16 logits')
        result = {'status': 'COMPLETE', 'scope': 'ONE_GPU_NATIVE_CE_ONLY_NOT_FULL_MODEL',
                  'sequence': args.seq, 'vocab': args.vocab, 'chunk': args.chunk, 'input_sha256': identities,
                  'loss': compare(baseline_loss, candidate_loss.detach().transpose(0, 1)),
                  'bf16_logits_gradient': compare(baseline_grad, logits.grad)}
        with args.output.open('x') as stream: json.dump(result, stream, indent=2); stream.write('\n')
        print(json.dumps(result, indent=2), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__': main()
