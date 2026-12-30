"""CPU checks for the opt-in QSA teacher conversion hoist."""
import os
import unittest
from unittest.mock import patch

import torch

from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss
from qwen_sft.megatron.flash_next import qsa_native


class TeacherPrecastTest(unittest.TestCase):
    def compare(self, dtype, mode):
        torch.manual_seed(113)
        lengths, valid, block, budget = (13, 9), (11, 8), 2, 2
        total = sum(lengths)
        q = torch.randn(total, 2, 4, dtype=dtype, requires_grad=True)
        keys = [torch.randn(n // block, 4, dtype=dtype, requires_grad=True) for n in valid]
        # Strided teacher tensors exercise non-contiguous gather/cast order.
        tq = torch.randn(total, 2, 8, dtype=dtype)[..., ::2].requires_grad_()
        tk = torch.randn(total, 1, 8, dtype=dtype)[..., ::2].requires_grad_()
        self.assertFalse(tq.is_contiguous())
        self.assertFalse(tk.is_contiguous())
        ids = []
        for n in valid:
            row = torch.full((n, budget), -1, dtype=torch.long)
            for i in range(n):
                count = min((i + 1) // block, budget)
                if count:
                    row[i, :count] = torch.arange((i + 1) // block - count, (i + 1) // block)
            ids.append(row)
        kwargs = dict(valid_lengths=valid, block_size=block, budget_blocks=budget,
                      query_chunk=3, mtp=True, record_selections=(mode == 'fallback'))
        if mode == 'selected':
            kwargs['selected_block_ids'] = ids
        if mode == 'dense':
            kwargs['budget_blocks'] = 20
            kwargs['dense_implicit'] = True
        old = qsa_kl_loss(q, keys, tq, tk, lengths, **kwargs)
        old_grads = torch.autograd.grad(old.loss_sum, (q, *keys), retain_graph=False)
        new = qsa_kl_loss(q, keys, tq, tk, lengths, precast_teacher=True, **kwargs)
        new_grads = torch.autograd.grad(new.loss_sum, (q, *keys))
        torch.testing.assert_close(new.loss_sum, old.loss_sum, rtol=0, atol=0)
        for x, y in zip(new_grads, old_grads):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        self.assertEqual((new.valid_queries, new.pruned_queries, new.selections),
                         (old.valid_queries, old.pruned_queries, old.selections))
        self.assertIsNone(tq.grad)
        self.assertIsNone(tk.grad)

    def test_dtypes_and_selection_modes(self):
        for dtype in (torch.bfloat16, torch.float32, torch.float64):
            for mode in ('fallback', 'selected', 'dense'):
                with self.subTest(dtype=dtype, mode=mode):
                    self.compare(dtype, mode)

    def test_empty_and_invalid(self):
        q = torch.randn(2, 1, 2, requires_grad=True)
        k = torch.empty(0, 2, requires_grad=True)
        teacher = torch.randn(2, 1, 2)
        result = qsa_kl_loss(q, [k], teacher, teacher, [2], valid_lengths=[0], precast_teacher=True)
        self.assertEqual(result.valid_queries, 0)
        result.loss_sum.backward()
        with self.assertRaises(ValueError):
            qsa_kl_loss(q, [k], teacher, teacher, [2], valid_lengths=[0], precast_teacher=1)

    def test_opt_in_setting_is_validated_and_immutable(self):
        previous = qsa_native._PRECAST_TEACHER
        try:
            qsa_native._PRECAST_TEACHER = None
            with patch.dict(os.environ, {}, clear=True):
                self.assertFalse(qsa_native.precast_teacher_enabled())
                os.environ['QWEN_FLASH_QSA_PRECAST_TEACHER'] = '1'
                with self.assertRaises(RuntimeError):
                    qsa_native.precast_teacher_enabled()
            qsa_native._PRECAST_TEACHER = None
            with patch.dict(os.environ, {'QWEN_FLASH_QSA_PRECAST_TEACHER': 'yes'}):
                with self.assertRaises(ValueError):
                    qsa_native.precast_teacher_enabled()
        finally:
            qsa_native._PRECAST_TEACHER = previous


if __name__ == '__main__':
    unittest.main()
