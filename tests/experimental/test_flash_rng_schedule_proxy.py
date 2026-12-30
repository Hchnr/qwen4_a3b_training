"""CPU-only contracts; these do not implement TE or FSDP."""
import importlib.util
from pathlib import Path
import unittest

import torch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('flash_rng_schedule_proxy',
        ROOT/'tools/experimental/flash_rng_schedule_proxy.py')
proxy=importlib.util.module_from_spec(spec);spec.loader.exec_module(proxy)


class ScheduleContract(unittest.TestCase):
    def test_native_order_with_simulated_residency_keeps_rng_and_gradients(self):
        for stochastic in (False,True):
            a=proxy.run('baseline',stochastic=stochastic);b=proxy.run('retain',stochastic=stochastic)
            self.assertEqual((a['simulated_gathers'],b['simulated_gathers']),(4,1))
            self.assertEqual(a['events'],b['events'])
            self.assertTrue(torch.equal(a['rng_after'],b['rng_after']))
            self.assertEqual(a['next_value'],b['next_value'])
            self.assertTrue(torch.equal(a['loss'],b['loss']))
            self.assertTrue(torch.equal(a['gradient'],b['gradient']))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a['outputs'],b['outputs'],strict=True)))

    def test_longpack_changes_next_rng_even_when_mock_math_agrees(self):
        a=proxy.run('baseline');b=proxy.run('longpack')
        self.assertTrue(torch.equal(a['loss'],b['loss']))
        self.assertTrue(torch.equal(a['gradient'],b['gradient']))
        self.assertFalse(torch.equal(a['rng_after'],b['rng_after']))
        self.assertNotEqual(a['next_value'],b['next_value'])

    def test_layer_reordering_can_change_outputs_with_identical_final_rng(self):
        a=proxy.run('baseline',stochastic=True);b=proxy.run('reordered',stochastic=True)
        self.assertTrue(torch.equal(a['rng_after'],b['rng_after']))
        self.assertEqual(a['next_value'],b['next_value'])
        self.assertNotEqual(a['events'],b['events'])
        self.assertTrue(any(not torch.equal(x,y) for x,y in zip(a['outputs'],b['outputs'],strict=True)))

    def test_recorded_tiny_gradients_reproduce_adam_first_step_amplification(self):
        a=proxy.adam_first_update(0.003143310546875,-7.736697682503291e-8)
        b=proxy.adam_first_update(0.003143310546875,0.0)
        self.assertAlmostEqual(abs(a-b),0.0008855401538312435,delta=3e-10)
        c=proxy.adam_first_update(-0.0028228759765625,-5.802523617148836e-8)
        d=proxy.adam_first_update(-0.0028228759765625,1.5473490577733173e-7)
        self.assertAlmostEqual(abs(c-d),0.0017922921106219292,delta=3e-10)


if __name__=='__main__':unittest.main()
