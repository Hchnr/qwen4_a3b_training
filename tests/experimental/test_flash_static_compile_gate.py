import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


path = Path(__file__).with_name('flash_static_compile_gate.py')
spec = importlib.util.spec_from_file_location('flash_static_compile_gate', path)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class StaticCompileGateTest(unittest.TestCase):
    def test_fixed_modes_and_graph_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for arm in ('a1', 'a2', 'b1', 'b2'):
                paths[arm] = Path(tmp) / arm
                paths[arm].mkdir()
                compiled = arm.startswith('b')
                report = {'static_compile_enabled': compiled, 'qsa_precast_teacher': False,
                          'static_moe_boundary': True,
                          'static_compile_dynamic': False if compiled else None,
                          'static_compile_fullgraph': False if compiled else None,
                          'dynamo_unique_graphs': int(compiled)}
                for rank in (0, 1):
                    (paths[arm] / f'rank-{rank}.json').write_text(json.dumps(report))
            self.assertEqual(len(gate.validate_modes(paths)), 8)
            path = paths['b2'] / 'rank-1.json'
            report = json.loads(path.read_text())
            report['dynamo_unique_graphs'] = 0
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'no observed static graph'):
                gate.validate_modes(paths)

    def test_unrelated_mode_and_wrong_arm_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for arm in ('a1', 'a2', 'b1', 'b2'):
                paths[arm] = Path(tmp) / arm
                paths[arm].mkdir()
                compiled = arm.startswith('b')
                report = {'static_compile_enabled': compiled, 'qsa_precast_teacher': False,
                          'static_moe_boundary': True,
                          'static_compile_dynamic': False if compiled else None,
                          'static_compile_fullgraph': False if compiled else None,
                          'dynamo_unique_graphs': int(compiled)}
                for rank in (0, 1):
                    (paths[arm] / f'rank-{rank}.json').write_text(json.dumps(report))
            path = paths['a1'] / 'rank-0.json'
            report = json.loads(path.read_text())
            report['qsa_precast_teacher'] = True
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'unrelated QSA candidate'):
                gate.validate_modes(paths)
            report['qsa_precast_teacher'] = False
            report['static_compile_enabled'] = True
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'incorrect compile mode'):
                gate.validate_modes(paths)


if __name__ == '__main__':
    unittest.main()
