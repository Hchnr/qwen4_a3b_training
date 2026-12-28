"""CPU contracts for real-data vision stack GPU parity gate's input and comparator."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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

    def test_initial_parameters_and_buffers_are_exactly_compared(self):
        model = torch.nn.Linear(4, 2).to(dtype=torch.bfloat16)
        model.register_buffer("scalar", torch.tensor(2))
        original = gate._snapshot_initial_state(model)
        replica = gate._snapshot_initial_state(model)
        self.assertEqual(gate._initial_fingerprint(original), gate._initial_fingerprint(replica))
        gate._assert_identical_initial_state(replica, original)
        for name in original:
            bad = {key: value.clone() for key, value in original.items()}
            bad[name].reshape(-1)[0] += 1
            self.assertNotEqual(gate._initial_fingerprint(original), gate._initial_fingerprint(bad))
            with self.assertRaisesRegex(AssertionError, "initial state mismatch"):
                gate._assert_identical_initial_state(bad, original)
        with self.assertRaisesRegex(AssertionError, "keys differ"):
            gate._assert_identical_initial_state({}, original)
        # Numerical equality treats signed zeros as equal; the gate must still
        # reject any difference in the raw initial bytes.
        with self.assertRaisesRegex(AssertionError, "initial state mismatch"):
            gate._assert_identical_initial_state({"p": torch.tensor([-0.0])}, {"p": torch.tensor([0.0])})

    def test_original_and_compact_segment_traces_both_require_exact_match(self):
        # The helper module's pytest decorator is irrelevant to this CPU-only
        # check; stub it so this file can run on hosts without pytest.
        pytest_stub = SimpleNamespace(mark=SimpleNamespace(skipif=lambda *a, **k: lambda fn: fn))
        contract_file = _ROOT.parents[1] / "tests/contract/test_qwen35_compact_padding_gpu.py"
        spec = importlib.util.spec_from_file_location("compact_padding_contract_for_cpu", contract_file)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"pytest": pytest_stub}):
            spec.loader.exec_module(module)
        original, compact = (9, 7, 2, 2, 2), (9, 7, 6)
        module._assert_trace_segments(original, original, compact)
        module._assert_trace_segments(compact, original, compact)
        with self.assertRaisesRegex(AssertionError, "traced segment layout differs"):
            module._assert_trace_segments((9, 7, 5, 1), original, compact)


if __name__ == "__main__":
    unittest.main()
