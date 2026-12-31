import unittest

import torch

from tools.experimental.flash_next_owner_contract_math import close_enough, logical_grad_match


class OwnerContractMathTest(unittest.TestCase):
    def test_bounds_and_nonfinite(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        self.assertTrue(close_enough(x, x + 0.001))
        self.assertFalse(close_enough(x, x + 0.1))
        self.assertFalse(close_enough(x, torch.tensor([1.0, float('nan'), 3.0])))
        self.assertFalse(close_enough(x, torch.tensor([1.0])))

    def test_logical_owner_alignment_and_missing_gradients(self):
        order = tuple(owner + 8 * slot for owner in range(8) for slot in range(64))
        original = [[torch.tensor([[float(owner * 64 + slot)] for slot in range(64)])
                     for owner in range(8)] for _ in range(2)]
        candidate = [[torch.tensor([[float(order[owner * 64 + slot])] for slot in range(64)])
                      for owner in range(8)] for _ in range(2)]
        for owner in range(8):
            self.assertTrue(logical_grad_match(original, candidate, order, owner))
        candidate[0][3][7] += 2
        self.assertFalse(logical_grad_match(original, candidate, order, 3))
        self.assertFalse(logical_grad_match(original, candidate, order, 8))
        self.assertFalse(logical_grad_match(original[:1], candidate, order, 0))
        malformed = list(order)
        malformed[1] = malformed[0]
        self.assertFalse(logical_grad_match(original, candidate, malformed, 0))


if __name__ == '__main__':
    unittest.main()
