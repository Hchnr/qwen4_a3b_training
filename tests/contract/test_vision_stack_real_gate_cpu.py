"""CPU contracts for real-data vision stack GPU parity gate's input and comparator."""
import importlib.util
from pathlib import Path
import sys
import unittest

import torch

_ROOT = Path(__file__).resolve().parents[2] / "tools/vision_stack_real_gate"
sys.path.insert(0, str(_ROOT))
_SPEC = importlib.util.spec_from_file_location("vision_stack_real_gate", _ROOT / "gate.py")
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)


class GateContracts(unittest.TestCase):
    def test_complete_images_only_and_distinct_first_last(self):
        pixels = torch.arange(3 * 2 + 1 * 4).reshape(-1, 1)
        grid = torch.tensor([[1, 2, 3], [1, 2, 2]])
        a, b = gate._extract_images(pixels, grid)
        self.assertTrue(torch.equal(a[0], pixels[:6]))
        self.assertEqual(a[1].tolist(), [[1, 2, 3]])
        self.assertTrue(torch.equal(b[0], pixels[6:]))
        self.assertEqual(b[1].tolist(), [[1, 2, 2]])
        for bad_pixels, bad_grid in ((pixels[:-1], grid), (pixels, grid[:1]),
                                     (pixels, torch.tensor([[1, 0, 3], [1, 2, 2]]))):
            with self.assertRaises(ValueError):
                gate._extract_images(bad_pixels, bad_grid)

    def test_relative_comparison_checks_shape_finite_and_error(self):
        ref = torch.tensor([1.0, -1.0])
        self.assertEqual(gate._check("same", ref.clone(), ref), 0)
        for candidate in (ref[:1], torch.tensor([float("nan"), 1.0]), -ref):
            with self.assertRaises(AssertionError):
                gate._check("bad", candidate, ref)


if __name__ == "__main__":
    unittest.main()
