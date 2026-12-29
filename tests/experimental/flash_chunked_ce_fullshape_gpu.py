"""Single GPU, full 4K x 248320 BF16 logits, pinned native Megatron CE.

Run one variant per new process on an explicitly allocated GPU. Hashes cover
every logit, loss and gradient element; the allocator peak encloses forward and
backward, including the candidate's full BF16 gradient and FP32 chunk buffers.
This is not an 180B/FSDP/optimizer/throughput test.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from megatron.core.ops.loss.cross_entropy import vocab_parallel_cross_entropy
from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce


class Language:
    config = SimpleNamespace(tensor_model_parallel_size=1)
    def compute_language_model_loss(self, labels, logits):
        target = labels.transpose(0, 1).contiguous()
        return vocab_parallel_cross_entropy(logits, target, tp_group=dist.group.WORLD).transpose(0, 1).contiguous()


def digest_tensor(tensor, *, chunk=32):
    value = tensor.detach()
    h = hashlib.sha256()
    if value.ndim == 0:
        value = value.reshape(1)
    for start in range(0, value.shape[0], chunk):
        block = value[start:start + chunk].contiguous().cpu().view(torch.uint8).numpy()
        h.update(memoryview(block))
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=('baseline', 'candidate'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--chunk', type=int, default=64)
    parser.add_argument('--seq', type=int, default=4096)
    parser.add_argument('--vocab', type=int, default=248320)
    parser.add_argument('--port', type=int, default=39683)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.chunk <= 16384 or args.seq < 1 or args.vocab < 2:
        raise ValueError('output must be new and dimensions valid')
    if os.environ.get('CUDA_VISIBLE_DEVICES') is None or torch.cuda.device_count() != 1:
        raise ValueError('exactly one explicitly selected GPU is required')
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{args.port}',
                            rank=0, world_size=1, device_id=device)
    try:
        torch.manual_seed(33221)
        logits = torch.randn((args.seq, 1, args.vocab), device=device, dtype=torch.bfloat16,
                             requires_grad=True)
        labels = torch.randint(args.vocab, (1, args.seq), device=device, dtype=torch.int64)
        positions = torch.arange(args.seq, device=device, dtype=torch.float32)
        weights = 1.0 + 0.2 * torch.sin(positions / 9)
        input_sha = digest_tensor(logits)
        label_sha = digest_tensor(labels)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        initial = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        language = Language()
        loss = (language.compute_language_model_loss(labels, logits) if args.variant == 'baseline'
                else chunked_native_ce(language, labels, logits, args.chunk))
        (loss * weights.unsqueeze(0)).sum().backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        memory = {'before_bytes': initial, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
        if logits.grad is None or logits.grad.dtype != torch.bfloat16:
            raise RuntimeError('BF16 input gradient is missing')
        report = {'status': 'PASS', 'scope': 'ONE_GPU_NATIVE_CE_ONLY_NOT_FULL_MODEL',
                  'variant': args.variant, 'sequence': args.seq, 'vocab': args.vocab,
                  'chunk': args.chunk, 'gradient_dtype': str(logits.grad.dtype),
                  'gpu': torch.cuda.get_device_name(device), 'torch_version': torch.__version__,
                  'timing_seconds_forward_backward': elapsed, 'memory': memory,
                  'input_sha256': input_sha, 'labels_sha256': label_sha,
                  'input_sha256_after_backward': digest_tensor(logits),
                  'per_position_loss_sha256': digest_tensor(loss),
                  'full_logits_gradient_sha256': digest_tensor(logits.grad)}
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True); stream.write('\n')
        print(json.dumps(report, sort_keys=True), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
