"""Unexecuted, single-GPU synthetic QSA gate and microbenchmark.

Use only when a GPU has been explicitly allocated to this diagnostic. This does
not exercise the real model, FSDP, EP or the training environment switch.
"""
import argparse
import json
import statistics
import time

import torch

from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--length', type=int, default=256, help='single synthetic document, 4..2048')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--mtp', action='store_true')
    parser.add_argument('--benchmark-on-gate-failure', action='store_true',
                        help='run exploratory timing despite strict failure; still exit nonzero')
    args = parser.parse_args()
    if not 4 <= args.length <= 2048 or not 1 <= args.warmup <= 20 or not 1 <= args.repeats <= 100:
        parser.error('invalid length, warmup or repeat count')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required; no CPU result is a GPU benchmark')
    torch.manual_seed(512)
    torch.cuda.manual_seed_all(512)
    device = torch.device('cuda', torch.cuda.current_device())
    q = torch.randn(args.length, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn(args.length // 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    tq = torch.randn(args.length, 24, 256, device=device, dtype=torch.bfloat16)
    tk = torch.randn(args.length, 2, 256, device=device, dtype=torch.bfloat16)

    def run(shared):
        loss = qsa_kl_loss(q, [key], tq, tk, (args.length,), query_chunk=64, mtp=args.mtp,
                           dense_implicit=True, teacher_shared_keys=shared).loss_sum
        grads = torch.autograd.grad(loss, (q, key))
        return (loss.detach(), *(g.detach() for g in grads))

    def compare(a, b):
        entries = []
        for x, y in zip(a, b, strict=True):
            diff = (x.float() - y.float()).abs()
            entries.append({'bitwise_equal': torch.equal(x, y),
                            'differing_elements': int((diff != 0).sum().item()),
                            'max_abs': float(diff.max().item()) if diff.numel() else 0.0})
        return entries

    # Fixed, strict gate: no relaxation after seeing the result. Both A/A and
    # B/B must also be exact before the A/B comparison is accepted.
    a1, a2, b1, b2 = run(False), run(False), run(True), run(True)
    checks = {'aa': compare(a1, a2), 'bb': compare(b1, b2), 'ab': compare(a1, b1)}
    report = {'kind': 'synthetic_qsa_gpu_gate', 'length': args.length, 'mtp': args.mtp,
              'torch': torch.__version__, 'device': torch.cuda.get_device_name(device),
              'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'checks': checks,
              'threshold': 'bitwise equality of loss and both indexer gradients'}
    failed = not all(row['bitwise_equal'] for values in checks.values() for row in values)
    if failed and not args.benchmark_on_gate_failure:
        report['status'] = 'STRICT_GATE_FAILED_NO_BENCHMARK'
        print(json.dumps(report, sort_keys=True), flush=True)
        raise SystemExit(1)
    del a1, a2, b1, b2
    samples = {'baseline': [], 'candidate': []}
    peaks = {'baseline': [], 'candidate': []}
    # Alternate order to reduce, but not eliminate, ordering effects.
    for iteration in range(args.warmup + args.repeats):
        order = (('baseline', False), ('candidate', True))
        if iteration % 2:
            order = tuple(reversed(order))
        for label, shared in order:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            result = run(shared)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated(device)
            del result
            if iteration >= args.warmup:
                samples[label].append(elapsed)
                peaks[label].append(peak)
    report['status'] = ('STRICT_GATE_FAILED_EXPLORATORY_TIMING_ONLY' if failed
                        else 'STRICT_GATE_PASSED_SYNTHETIC_ONLY')
    report['timing_seconds'] = samples
    report['median_seconds'] = {k: statistics.median(v) for k, v in samples.items()}
    report['peak_allocated_bytes'] = peaks
    print(json.dumps(report, sort_keys=True), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
