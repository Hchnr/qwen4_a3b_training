"""Preregistered synthetic single-device QSA numerical holdout; never trains."""
import argparse
import json
import os
import time

import torch

from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss
from qwen_sft.megatron.flash_next.qsa_native import selected_blocks_from_native


GEOMETRIES = (
    ((701, 545, 802), (701, 545, 0)),
    ((1001, 1047), (1001, 917)),
    ((3, 509, 760, 776), (3, 509, 760, 0)),
    ((1459, 542, 47), (1459, 542, 0)),
)


def compare(a, b, *, atol, rtol, l2_limit=None):
    af, bf = a.detach().double(), b.detach().double()
    error = (af - bf).abs()
    allowed = atol + rtol * af.abs()
    count = int((error > allowed).sum().item())
    l2 = float(error.norm().item()) / max(float(af.norm().item()), 1e-12)
    return {'bitwise_equal': torch.equal(a, b), 'elements': a.numel(), 'violations': count,
            'max_abs': float(error.max().item()) if error.numel() else 0.0,
            'max_normalized': float((error / allowed).max().item()) if error.numel() else 0.0,
            'relative_l2': l2, 'finite': bool(torch.isfinite(af).all().item() and torch.isfinite(bf).all().item()),
            'within_exploration': count == 0 and (l2_limit is None or l2 <= l2_limit)}


def expected_ids(real):
    rows = torch.arange(real, dtype=torch.int64)
    blocks = torch.arange(real // 4, dtype=torch.int64)
    return blocks.expand(real, -1).masked_fill(blocks[None, :] >= (rows[:, None] + 1) // 4, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtype', required=True, choices=('bf16', 'fp32'))
    parser.add_argument('--tf32', required=True, choices=('on', 'off'))
    parser.add_argument('--cpu-smoke', action='store_true')
    args = parser.parse_args()
    if args.cpu_smoke:
        device = torch.device('cpu')
        Dense = type('_DenseQSASelection', (), {})
        selection = Dense()
        geometries, proxies = (((13, 12, 7), (13, 9, 0)),), (0,)
    else:
        if not torch.cuda.is_available():
            raise SystemExit('H100 CUDA required')
        if args.tf32 == 'off':
            if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1' or os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
                raise SystemExit('TF32 off requires CUDA override unset and NVIDIA_TF32_OVERRIDE=0 at process start')
            torch.backends.cuda.matmul.allow_tf32 = False
        else:
            if os.environ.get('NVIDIA_TF32_OVERRIDE') == '0':
                raise SystemExit('TF32 on conflicts with NVIDIA_TF32_OVERRIDE=0')
            torch.backends.cuda.matmul.allow_tf32 = True
        from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import _DENSE_QSA_SELECTION
        selection = _DENSE_QSA_SELECTION
        device = torch.device('cuda', torch.cuda.current_device())
        geometries, proxies = GEOMETRIES, range(16)
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    metadata = {'kind': 'CPU_SMOKE_NOT_HOLDOUT' if args.cpu_smoke else 'SYNTHETIC_SINGLE_GPU_HOLDOUT',
                'dtype': args.dtype, 'tf32_requested': args.tf32, 'device': str(device),
                'torch': torch.__version__, 'rank_kind': 'single-device synthetic proxy; not real rank',
                'thresholds': {'loss_atol': 1e-6, 'loss_rtol': 1e-5,
                    'grad_atol': 0.002 if dtype == torch.bfloat16 else 1e-5,
                    'grad_rtol': 0.05 if dtype == torch.bfloat16 else 1e-4,
                    'grad_relative_l2_max': 0.007 if dtype == torch.bfloat16 else 1e-4},
                'original_strict_gate': 'FAILED_IN_PRIOR_EXPERIMENT_AND_STILL_REQUIRED_FOR_TRAINING'}
    if not args.cpu_smoke:
        metadata.update(gpu_name=torch.cuda.get_device_name(device),
                        tf32_actual=torch.backends.cuda.matmul.allow_tf32,
                        tf32_env={k: os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')})
    print(json.dumps({'metadata': metadata}, sort_keys=True), flush=True)
    failures, total = 0, 0
    for proxy in proxies:
        seed = 12019 if args.cpu_smoke else 11017 + proxy
        lengths, valid = geometries[proxy % len(geometries)]
        torch.manual_seed(seed)
        if not args.cpu_smoke:
            torch.cuda.manual_seed_all(seed)
        physical = sum(lengths)
        q = torch.randn(physical, 4, 128, device=device, dtype=dtype, requires_grad=True)
        keys = [torch.randn(n // 4, 128, device=device, dtype=dtype, requires_grad=True) for n in valid]
        tq = torch.randn(physical, 24, 256, device=device, dtype=dtype)
        tk = torch.randn(physical, 2, 256, device=device, dtype=dtype)
        ids = selected_blocks_from_native(selection, lengths, valid, block_size=4, budget=512, device=device)
        selections_ok = all(torch.equal(actual.cpu().long(), expected_ids(n)) for actual, n in zip(ids, valid, strict=True))
        for mtp in (False, True):
            if not args.cpu_smoke:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            def run(shared):
                result = qsa_kl_loss(q, keys, tq, tk, lengths, valid_lengths=valid, block_size=4,
                    budget_blocks=512, query_chunk=64, mtp=mtp, dense_implicit=True,
                    teacher_shared_keys=shared)
                grads = torch.autograd.grad(result.loss_sum, (q, *keys))
                return result, tuple(v.detach() for v in grads)
            a1, a2, b1, b2 = run(False), run(False), run(True), run(True)
            a_exact = torch.equal(a1[0].loss_sum, a2[0].loss_sum) and all(torch.equal(x, y) for x, y in zip(a1[1], a2[1], strict=True))
            b_exact = torch.equal(b1[0].loss_sum, b2[0].loss_sum) and all(torch.equal(x, y) for x, y in zip(b1[1], b2[1], strict=True))
            loss = compare(a1[0].loss_sum, b1[0].loss_sum, atol=1e-6, rtol=1e-5)
            params = metadata['thresholds']
            gradients = [compare(x, y, atol=params['grad_atol'], rtol=params['grad_rtol'],
                                 l2_limit=params['grad_relative_l2_max']) for x, y in zip(a1[1], b1[1], strict=True)]
            expected_queries = sum(max(0, max(0, n - int(mtp)) - 3) for n in valid)
            stats_ok = all((r.valid_queries, r.pruned_queries) == (expected_queries, 0) for r in (a1[0], a2[0], b1[0], b2[0]))
            exploratory_pass = (selections_ok and stats_ok and a_exact and b_exact and loss['finite']
                                and loss['within_exploration'] and all(g['finite'] and g['within_exploration'] for g in gradients))
            if not args.cpu_smoke:
                torch.cuda.synchronize(device)
            row = {'proxy': proxy, 'seed': seed, 'lengths': lengths, 'valid_lengths': valid, 'mtp': mtp,
                   'native_dense_ids_match_cpu': selections_ok, 'metadata_match': stats_ok,
                   'aa_exact': a_exact, 'bb_exact': b_exact, 'strict_ab_exact': loss['bitwise_equal'] and all(g['bitwise_equal'] for g in gradients),
                   'loss_reference': float(a1[0].loss_sum.item()), 'loss_candidate': float(b1[0].loss_sum.item()),
                   'loss_error': loss, 'q_and_document_key_grad_errors': gradients,
                   'exploratory_pass': exploratory_pass, 'elapsed_seconds': time.perf_counter() - start,
                   'peak_allocated_bytes': None if args.cpu_smoke else torch.cuda.max_memory_allocated(device)}
            print(json.dumps({'case': row}, sort_keys=True, allow_nan=False), flush=True)
            failures += not exploratory_pass
            total += 1
    print(json.dumps({'summary': {'cases': total, 'exploratory_failures': failures,
                                 'status': 'EXPLORATION_NOT_TRAINING_ACCEPTANCE'}}, sort_keys=True), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
