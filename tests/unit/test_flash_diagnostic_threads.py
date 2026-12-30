import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from qwen_sft.megatron.flash_next.diagnostic_threads import (
    requested_diagnostic_threads,
    verify_actual_threads,
)


class DiagnosticThreadsTest(unittest.TestCase):
    def test_opt_in_requires_matching_canonical_environment(self):
        self.assertIsNone(requested_diagnostic_threads({}))
        self.assertEqual(requested_diagnostic_threads({
            'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '8', 'OMP_NUM_THREADS': '8',
        }), 8)
        self.assertEqual(requested_diagnostic_threads({
            'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '16', 'OMP_NUM_THREADS': '16',
        }), 16)
        for value, omp in [('1', '1'), ('02', '02'), ('8', '2'), ('16', '8'), ('8', ''), ('-8', '-8')]:
            with self.subTest(value=value, omp=omp), self.assertRaises(ValueError):
                requested_diagnostic_threads({'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': value, 'OMP_NUM_THREADS': omp})

    def test_torch_respects_fresh_process_environment(self):
        for threads in ('2', '8', '16'):
            with self.subTest(threads=threads):
                env = {**os.environ, 'OMP_NUM_THREADS': threads, 'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': threads}
                # MKL_NUM_THREADS can override OMP_NUM_THREADS in PyTorch;
                # exercise OMP in a clean environment while runtime still
                # verifies the actual thread count in the real launcher.
                env.pop('MKL_NUM_THREADS', None)
                code = ('import torch; '
                        'from qwen_sft.megatron.flash_next.diagnostic_threads import '
                        'requested_diagnostic_threads, verify_actual_threads; '
                        'verify_actual_threads(requested_diagnostic_threads(), torch)')
                subprocess.run([sys.executable, '-c', code], env=env, check=True, timeout=30)

    def test_runtime_thread_change_is_rejected(self):
        class Changed:
            @staticmethod
            def get_num_threads():
                return 1

        with self.assertRaises(RuntimeError):
            verify_actual_threads(8, Changed())

    def test_fused_adamw_thread_count_preserves_small_cpu_updates(self):
        import torch

        original_threads = torch.get_num_threads()
        generator = torch.Generator().manual_seed(147)
        initial = torch.randn(262_147, generator=generator)
        gradients = [torch.randn(initial.shape, generator=generator) for _ in range(3)]
        outcomes = []
        try:
            for count in (2, 8, 16):
                torch.set_num_threads(count)
                parameter = torch.nn.Parameter(initial.clone())
                optimizer = torch.optim.AdamW([parameter], lr=1e-4, fused=True)
                for gradient in gradients:
                    parameter.grad = gradient.clone()
                    optimizer.step()
                state = optimizer.state[parameter]
                outcomes.append((parameter.detach().clone(), state['exp_avg'].clone(),
                                 state['exp_avg_sq'].clone(), state['step'].clone()))
        finally:
            torch.set_num_threads(original_threads)
        for candidate in outcomes[1:]:
            for first, second in zip(outcomes[0], candidate, strict=True):
                self.assertTrue(torch.equal(first, second))

    def test_unsynchronized_optimizer_experiment_is_rejected(self):
        import torch
        from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW

        parameter = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
        optimizer = BucketedCPUShardAdamW([{'params': [parameter]}], lr=1e-4, weight_decay=0,
                                         betas=(0.9, 0.999), eps=1e-8,
                                         synchronize_preflight=False)
        with patch.dict(os.environ, {'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '8', 'OMP_NUM_THREADS': '8'}):
            with self.assertRaisesRegex(RuntimeError, 'WORLD optimizer preflight'):
                optimizer.step()


if __name__ == '__main__':
    unittest.main()
