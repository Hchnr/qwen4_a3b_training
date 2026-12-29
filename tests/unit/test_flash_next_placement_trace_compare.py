import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    'placement_trace_compare', Path(__file__).resolve().parents[2] / 'tools/flash_next_placement_trace_compare.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class PlacementTraceCompareTest(unittest.TestCase):
    def test_fit_is_balanced_deterministic_bijection(self):
        counts = {(node, step, 'trunk.0'): [100 if i < 64 else 1 for i in range(512)]
                  for node in range(2) for step in (2, 3)}
        mapping = mod.fit(counts, ['trunk.0'], {2, 3})
        mod.validate(mapping, ['trunk.0'])
        self.assertEqual(mapping, mod.fit(counts, ['trunk.0'], {2, 3}))
        values = mod.evaluate(counts, ['trunk.0'], {2, 3}, {'placed': mapping})
        for node in values:
            self.assertEqual(node['original']['p50'], 51200 / (512 * 1 + 64 * 99))
            self.assertEqual(node['placed']['p50'], 1.0)
            self.assertEqual(node['placed']['improved_layer_steps'], 2)

    def test_bad_layout_rejected(self):
        with self.assertRaises(ValueError):
            mod.validate({'trunk.0': [[0] * 64 for _ in range(8)]}, ['trunk.0'])

    def test_summary_tail_uses_declared_nearest_lower_index(self):
        value = mod.summary(list(range(1, 101)))
        self.assertEqual((value['p50'], value['p95'], value['p99'], value['max']),
                         (50.5, 95, 99, 100))


if __name__ == '__main__':
    unittest.main()
