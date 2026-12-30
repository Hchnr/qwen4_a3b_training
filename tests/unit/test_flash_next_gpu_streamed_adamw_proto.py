"""CPU first; optional CUDA correctness gate only on an idle/reserved GPU."""
import os
import unittest

import torch

from tools.flash_next_gpu_streamed_adamw_proto import StreamedAdamWPrototype


class StreamedAdamWTest(unittest.TestCase):
    def test_single_tensor_100_steps(self):
        name = os.environ.get('FLASH_STREAMED_ADAM_DEVICE', 'cpu')
        if name not in ('cpu', 'cuda'):
            raise ValueError('device must be cpu or cuda')
        if name == 'cuda' and not torch.cuda.is_available():
            self.fail('CUDA mode requires one idle and reserved GPU')
        device = torch.device(name, 0) if name == 'cuda' else torch.device('cpu')
        torch.manual_seed(813)
        x = torch.randn(53, dtype=torch.bfloat16, device=device)
        x[0] = 1.0078125
        ref = torch.nn.Parameter(x.detach().cpu().float().clone())
        refopt = torch.optim.AdamW([ref], lr=0.003, betas=(0.8, 0.98), weight_decay=0.1, fused=True)
        candidate = StreamedAdamWPrototype(x, chunk_elements=7, lr=0.003,
                                           betas=(0.8, 0.98), weight_decay=0.1)
        with self.assertRaises(ValueError):
            candidate.step(torch.zeros(53, dtype=torch.float64, device=device))
        self.assertEqual(candidate.steps, 0)
        self.assertFalse(candidate.poisoned)
        max_master = max_moment = max_bf16 = 0.
        for iteration in range(100):
            grad = None if iteration % 7 == 0 else ((torch.arange(53, dtype=torch.float32) - 3) * 0.003 +
                                                    (iteration + 1) * 0.0007)
            ref.grad = grad
            refopt.step()
            ref.grad = None
            changed = candidate.step(None if grad is None else grad.to(device))
            self.assertEqual(changed, grad is not None)
            max_master = max(max_master, float((candidate.master-ref.detach()).abs().max()))
            torch.testing.assert_close(candidate.master, ref.detach(), rtol=2e-4, atol=5e-7)
            refstate = refopt.state.get(ref, {})
            if refstate:
                self.assertEqual(candidate.steps, int(refstate['step']))
                for actual, key in ((candidate.m, 'exp_avg'), (candidate.v, 'exp_avg_sq')):
                    max_moment = max(max_moment, float((actual-refstate[key]).abs().max()))
                    torch.testing.assert_close(actual, refstate[key], rtol=2e-4, atol=5e-7)
            diff = (x.cpu().float()-ref.detach().bfloat16().float()).abs().max()
            max_bf16 = max(max_bf16, float(diff))
            torch.testing.assert_close(x.cpu(), ref.detach().bfloat16(), rtol=0.008, atol=0.0001)
        print(f'streamed-adam device={device} steps={candidate.steps} max_master={max_master:.9g} '
              f'max_moment={max_moment:.9g} max_bf16={max_bf16:.9g}', flush=True)


if __name__ == '__main__':
    unittest.main()
