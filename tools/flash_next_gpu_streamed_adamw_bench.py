"""Small isolated CUDA transfer/AdamW benchmark, not a 180B or MFU test.

Use only a reserved idle GPU. No NCCL or FSDP. Simulates one FP32-master AdamW
parameter; timing includes transferring a clipped gradient and updated BF16
value for CPU AdamW, or transferring all three states both ways for GPU AdamW.
Both are synchronous baselines; neither models overlap, groups, per-rank NUMA
binding or interconnect contention. GPU memory, host-pinned memory, and extra
setup allocations are required. Different element counts must not be compared
as measured whole-model throughput.
"""
import argparse
import json
import sys
import time

import torch

from tools.flash_next_gpu_streamed_adamw_proto import StreamedAdamWPrototype


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm-reserved-gpu', action='store_true')
    p.add_argument('--elements', type=int, required=True)
    p.add_argument('--chunk', type=int, required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--max-host-gib', type=float, default=2.0)
    a = p.parse_args()
    if not a.confirm_reserved_gpu:
        p.error('requires an independently reserved idle GPU')
    if min(a.elements, a.chunk, a.threads, a.steps) <= 0 or a.warmup < 0:
        p.error('sizes, threads and steps must be positive; warmup may be zero')
    # Conservatively reserve room for initial/temporary copies beyond the two
    # optimizers' persistent states. This limit is not a measured host peak.
    estimated_host_bytes = a.elements * 40
    if estimated_host_bytes > a.max_host_gib * (1 << 30):
        p.error('estimated host footprint exceeds --max-host-gib')
    if not torch.cuda.is_available():
        p.error('CUDA unavailable')
    torch.set_num_threads(a.threads)
    device = torch.device('cuda', torch.cuda.current_device())
    torch.manual_seed(813)
    original = torch.randn(a.elements, dtype=torch.bfloat16, device=device)
    grad = torch.linspace(-0.5, 0.5, a.elements, dtype=torch.float32, device=device)
    cpu_value = original.clone()
    gpu_value = original.clone()
    cpu_param = torch.nn.Parameter(torch.empty(a.elements, dtype=torch.float32, pin_memory=True))
    cpu_param.data.copy_(original.float().cpu())
    cpu_m = torch.zeros(a.elements, dtype=torch.float32)
    cpu_v = torch.zeros(a.elements, dtype=torch.float32)
    pinned_grad = torch.empty(a.elements, dtype=torch.float32, pin_memory=True)
    cpu_opt = torch.optim.AdamW([cpu_param], lr=0.003, betas=(0.8, 0.98), weight_decay=0.1, fused=True)
    cpu_opt.state[cpu_param] = {'step': torch.zeros((), dtype=torch.float32),
                                'exp_avg': cpu_m, 'exp_avg_sq': cpu_v}
    gpu_opt = StreamedAdamWPrototype(gpu_value, chunk_elements=a.chunk, lr=0.003,
                                    betas=(0.8, 0.98), weight_decay=0.1)

    def run_cpu():
        pinned_grad.copy_(grad, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        cpu_param.grad = pinned_grad
        cpu_opt.step()
        cpu_param.grad = None
        cpu_value.copy_(cpu_param, non_blocking=True)
        torch.cuda.current_stream().synchronize()

    def timed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return time.perf_counter() - start

    measured = {'cpu': [], 'gpu_streamed': []}
    for i in range(a.warmup + a.steps):
        # Alternate order to reduce systematic order bias.
        order = [('cpu', run_cpu), ('gpu_streamed', lambda: gpu_opt.step(grad))]
        if i % 2:
            order.reverse()
        for name, fn in order:
            elapsed = timed(fn)
            if i >= a.warmup:
                measured[name].append(elapsed)
    errors = []
    for name, actual, expected, rtol, atol in (
        ('master', gpu_opt.master, cpu_param.detach(), 2e-4, 5e-7),
        ('m', gpu_opt.m, cpu_m, 2e-4, 5e-7), ('v', gpu_opt.v, cpu_v, 2e-4, 5e-7),
        ('bf16', gpu_value, cpu_value, 0.008, 0.0001),
    ):
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        except AssertionError as exc:
            errors.append({'tensor': name, 'message': str(exc)})
    result = {'device': torch.cuda.get_device_name(device), 'elements': a.elements,
              'chunk_elements': min(a.chunk, a.elements), 'threads': a.threads,
              'warmup': a.warmup, 'steps': a.steps, 'seconds_per_step': measured,
              'payload_bytes_per_step': {'cpu_gradient_d2h': a.elements * 4,
                                         'cpu_parameter_h2d_bf16_lower_bound': a.elements * 2,
                                         'streamed_state_h2d': a.elements * 12,
                                         'streamed_state_d2h': a.elements * 12},
              'max_abs_master_error': float((gpu_opt.master-cpu_param.detach()).abs().max()),
              'max_abs_m_error': float((gpu_opt.m-cpu_m).abs().max()),
              'max_abs_v_error': float((gpu_opt.v-cpu_v).abs().max()),
              'max_abs_bf16_error': float((gpu_value.float()-cpu_value.float()).abs().max()),
              'numerical_errors': errors,
              'caveat': 'single-tensor diagnostic; not MFU or an end-to-end training result'}
    print(json.dumps(result, indent=2))
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
