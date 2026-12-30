"""Unexecuted, single-GPU synthetic QSA gate and microbenchmark.

Use only when a GPU has been explicitly allocated to this diagnostic. This does
not exercise the real model, FSDP, EP or the training environment switch.
"""
import argparse
import json
import os
import statistics
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--length', type=int, default=256, help='single synthetic document, 4..2048')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--mtp', action='store_true')
    parser.add_argument('--dtype', choices=('bf16', 'fp32'), default='bf16')
    parser.add_argument('--tf32', choices=('default', 'on', 'off'), default='default')
    parser.add_argument('--inspect-key-gathers', action='store_true')
    parser.add_argument('--benchmark-on-gate-failure', action='store_true',
                        help='run exploratory timing despite strict failure; still exit nonzero')
    args = parser.parse_args()
    if not 4 <= args.length <= 2048 or not 1 <= args.warmup <= 20 or not 1 <= args.repeats <= 100:
        parser.error('invalid length, warmup or repeat count')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required; no CPU result is a GPU benchmark')
    if args.tf32 == 'off':
        if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1' or os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
            raise SystemExit('TF32 off requires launch with TORCH_ALLOW_TF32_CUBLAS_OVERRIDE unset and NVIDIA_TF32_OVERRIDE=0')
        torch.backends.cuda.matmul.allow_tf32 = False
    elif args.tf32 == 'on':
        if os.environ.get('NVIDIA_TF32_OVERRIDE') == '0':
            raise SystemExit('TF32 on conflicts with NVIDIA_TF32_OVERRIDE=0')
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(512)
    torch.cuda.manual_seed_all(512)
    device = torch.device('cuda', torch.cuda.current_device())
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    q = torch.randn(args.length, 4, 128, device=device, dtype=dtype, requires_grad=True)
    key = torch.randn(args.length // 4, 128, device=device, dtype=dtype, requires_grad=True)
    tq = torch.randn(args.length, 24, 256, device=device, dtype=dtype)
    tk = torch.randn(args.length, 2, 256, device=device, dtype=dtype)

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
                            'elements': diff.numel(),
                            'max_abs': float(diff.max().item()) if diff.numel() else 0.0,
                            'relative_l2': (float(diff.double().norm().item()) /
                                            max(float(x.double().norm().item()), 1e-300)),
                            'reference_l2': float(x.double().norm().item()),
                            'candidate_l2': float(y.double().norm().item()),
                            'reference_scalar': float(x.item()) if x.numel() == 1 else None,
                            'candidate_scalar': float(y.item()) if y.numel() == 1 else None})
        return entries

    # Fixed, strict gate: no relaxation after seeing the result. Both A/A and
    # B/B must also be exact before the A/B comparison is accepted.
    a1, a2, b1, b2 = run(False), run(False), run(True), run(True)
    checks = {'aa': compare(a1, a2), 'bb': compare(b1, b2), 'ab': compare(a1, b1)}
    report = {'kind': 'synthetic_qsa_gpu_forward_backward_microbenchmark',
              'length': args.length, 'mtp': args.mtp, 'dtype': args.dtype,
              'torch': torch.__version__, 'device': torch.cuda.get_device_name(device),
              'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
              'tf32_requested': args.tf32,
              'tf32_env': {k: os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')},
              'checks': checks,
              'threshold': 'bitwise equality of loss and both indexer gradients'}
    failed = not all(row['bitwise_equal'] for values in checks.values() for row in values)
    repeat_failed = not all(row['bitwise_equal'] for label in ('aa', 'bb') for row in checks[label])
    if repeat_failed:
        report['status'] = 'REPEATABILITY_GATE_FAILED_NO_BENCHMARK'
        print(json.dumps(report, sort_keys=True), flush=True)
        raise SystemExit(1)
    if failed and not args.benchmark_on_gate_failure:
        report['status'] = 'STRICT_GATE_FAILED_NO_BENCHMARK'
        print(json.dumps(report, sort_keys=True), flush=True)
        raise SystemExit(1)
    if args.inspect_key_gathers:
        class Observer(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.gathers = []

            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                output = function(*args, **(kwargs or {}))
                if (function is torch.ops.aten.index.Tensor and args[0].device == tk.device
                        and args[0].data_ptr() == tk.data_ptr() and isinstance(output, torch.Tensor)):
                    self.gathers.append({'shape': list(output.shape), 'dtype': str(output.dtype),
                                         'bytes': output.numel() * output.element_size()})
                return output

        evidence = {}
        for name, shared, reference in (('baseline', False, a1), ('candidate', True, b1)):
            observer = Observer()
            with observer:
                observed = run(shared)
            evidence[name] = {'teacher_key_gather_count': len(observer.gathers),
                              'largest_gather': max(observer.gathers, key=lambda v: v['bytes'], default=None),
                              'observed_vs_unobserved_exact': all(v['bitwise_equal'] for v in compare(reference, observed))}
            del observed
        report['key_gather_dispatch_observation'] = evidence
    del a1, a2, b1, b2
    samples = {'baseline': [], 'candidate': []}
    device_samples = {'baseline': [], 'candidate': []}
    peaks = {'baseline': [], 'candidate': []}
    # Alternate order to reduce, but not eliminate, ordering effects.
    for iteration in range(args.warmup + args.repeats):
        order = (('baseline', False), ('candidate', True))
        if iteration % 2:
            order = tuple(reversed(order))
        for label, shared in order:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            start = time.perf_counter()
            event_start.record()
            result = run(shared)
            event_end.record()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            device_elapsed = event_start.elapsed_time(event_end) / 1000
            peak = torch.cuda.max_memory_allocated(device)
            del result
            if iteration >= args.warmup:
                samples[label].append(elapsed)
                device_samples[label].append(device_elapsed)
                peaks[label].append(peak)
    report['status'] = ('STRICT_GATE_FAILED_EXPLORATORY_TIMING_ONLY' if failed
                        else 'STRICT_GATE_PASSED_SYNTHETIC_ONLY')
    report['timing_seconds'] = samples
    report['median_seconds'] = {k: statistics.median(v) for k, v in samples.items()}
    report['cuda_event_span_seconds'] = device_samples
    report['median_cuda_event_span_seconds'] = {k: statistics.median(v) for k, v in device_samples.items()}
    report['peak_allocated_bytes'] = peaks
    print(json.dumps(report, sort_keys=True), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
