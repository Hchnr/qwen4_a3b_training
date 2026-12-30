"""Reproducibility checks for the CPU-only normalization experiment."""
import importlib.util
import math
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('bf16_scaling_probe', ROOT/'tools/flash_next_bf16_scaling_probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ScalingProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.power_two = probe.experiment(1024)
        cls.ga8_count = probe.experiment(1264)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_same_forward_and_finite_oracle_errors(self):
        for result in (self.power_two, self.ga8_count):
            self.assertEqual(result['early_late_forward_max_abs'], 0)
            self.assertEqual(result['oracle_forward_max_abs'], 0)
            for key in ('early_late_relative_l2', 'early_oracle_relative_l2', 'late_oracle_relative_l2'):
                self.assertTrue(math.isfinite(result[key]))

    def test_non_power_of_two_changes_bf16_backward_rounding(self):
        # On this finite deterministic toy, scaling by 2**10 is exact. The
        # non-power-of-two count introduces measurable rounding differences.
        self.assertEqual(self.power_two['early_late_relative_l2'], 0)
        self.assertGreater(self.ga8_count['early_late_relative_l2'], 1e-4)

    def test_invalid_denominator_rejected(self):
        weights, samples = probe.inputs()
        with self.assertRaises(ValueError):
            probe.backward(weights, samples, 'late', 0)


if __name__ == '__main__':
    unittest.main()
