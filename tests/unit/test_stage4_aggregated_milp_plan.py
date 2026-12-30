"""Geometry-type MILP research contracts; synthetic data only."""
from collections import Counter
from pathlib import Path
import io
import json
import os
import struct
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage4_bounded_search import WITNESS, make_source
from test_stage4_milp_plan import FakeProcess, source_singletons
from tools.flash_next_stage4_aggregated_milp_plan import AggregatedMilpUnknown, _patterns, solve_aggregated_node_milp
from tools.flash_next_stage4_fresh_plan import FreshPlanIssue, audit_fresh_node
from tools.flash_next_stage4_milp_plan import MilpPlanUnknown
from tools import flash_next_stage4_aggregated_geometry_probe as geometry_probe


def repeated_witness():
    return make_source([[max(100, x // 100 * 100) for x in row] for row in WITNESS])


class AggregatedMilpTest(unittest.TestCase):
    def test_pattern_multiplicity_and_geometry_constraints(self):
        types = ((300, 100, 1), (400, 150, 3))
        p = _patterns(types, deadline=time.monotonic() + 5, max_patterns=100)
        self.assertNotIn((0, 0), p)
        self.assertIn((1, 1, 1), p)
        self.assertTrue(all(sum(types[i][0] for i in group) <= 2048
                            and sum(types[i][1] for i in group) <= 730 for group in p))

    def test_actual_pinned_highs_restores_63_occurrences_independently(self):
        rows = repeated_witness()
        venv = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
        with patch('tools.flash_next_stage4_aggregated_milp_plan.sys.executable', venv):
            try:
                plan = solve_aggregated_node_milp(rows, node=0, iteration=1, max_seconds=15)
            except MilpPlanUnknown as exc:
                if exc.code == 'solver_version_mismatch' and os.environ.get('REQUIRE_PINNED_SCIPY') != '1':
                    self.skipTest('control image SciPy differs; pinned worker test is required')
                raise
        self.assertTrue(audit_fresh_node(plan))
        original = {(p.rank, p.global_id, i): sample for p in rows for i, sample in enumerate(p.samples)}
        self.assertEqual(len(original), 63)
        for ranks in (plan.b, plan.aprime):
            self.assertEqual(Counter(item for rank in ranks for pack in rank for item in pack),
                             Counter({item: 1 for item in original}))
            for rank in ranks:
                for pack in rank:
                    self.assertTrue(1 <= len(pack) <= 3)
                    self.assertLessEqual(sum(original[item].trace['sequence_length'] for item in pack), 2048)
                    self.assertLessEqual(sum(original[item].trace['vision_tokens'] for item in pack), 730)
        for a, b in zip(plan.aprime, plan.b, strict=True):
            self.assertEqual([item for pack in a for item in pack], [item for pack in b for item in pack])

    def test_unknown_budget_and_missing_duplicate_source(self):
        rows = repeated_witness()
        with self.assertRaises(MilpPlanUnknown) as caught:
            solve_aggregated_node_milp(rows, node=0, iteration=1, max_seconds=0)
        self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
        with self.assertRaises(MilpPlanUnknown) as caught:
            solve_aggregated_node_milp(rows, node=0, iteration=1, max_patterns=1)
        self.assertEqual(caught.exception.code, 'candidate_budget')
        for bad in (rows[:-1], rows[:-1] + (rows[0],)):
            with self.assertRaises(FreshPlanIssue):
                solve_aggregated_node_milp(bad, node=0, iteration=1)
        with self.assertRaises(FreshPlanIssue) as caught:
            solve_aggregated_node_milp(source_singletons(1800), node=0, iteration=1)
        self.assertEqual(caught.exception.code, 'geometry_infeasible')

    def test_forged_pattern_counts_and_out_of_range_are_rejected(self):
        rows = repeated_witness()
        for values in ([(0, 24)], [(0, 12), (0, 12)], [(999999, 24)]):
            forged = b'O' + struct.pack('!I', len(values)) + b''.join(struct.pack('!IH', *v) for v in values)
            with patch('tools.flash_next_stage4_aggregated_milp_plan.subprocess.Popen', return_value=FakeProcess(forged)):
                with self.assertRaises(MilpPlanUnknown) as caught:
                    solve_aggregated_node_milp(rows, node=0, iteration=1)
                self.assertEqual(caught.exception.code, 'invalid_solution')

    def test_geometry_probe_never_prints_invalid_private_payload(self):
        capture = io.StringIO()
        with patch('sys.stdin', type('Input', (), {'buffer': io.BytesIO(b'PRIVATE /secret geometry')})()), \
             patch('sys.stdout', capture), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
            self.assertEqual(geometry_probe.main(), 1)
        self.assertEqual(json.loads(capture.getvalue())['code'], 'probe_rejected')
        self.assertNotIn('PRIVATE', capture.getvalue())
        self.assertNotIn('/secret', capture.getvalue())

    def test_solver_status_diagnostics_are_fixed_and_never_prove_feasibility(self):
        rows = repeated_witness()
        for status, incumbent in ((1, 1), (2, 0), (3, 0), (4, 0)):
            with self.subTest(status=status):
                reply = b'D' + bytes((status, incumbent, 1))
                with patch('tools.flash_next_stage4_aggregated_milp_plan.subprocess.Popen', return_value=FakeProcess(reply)):
                    with self.assertRaises(AggregatedMilpUnknown) as caught:
                        solve_aggregated_node_milp(rows, node=0, iteration=1)
                self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
                self.assertEqual(caught.exception.solver_status, status)
                self.assertEqual(caught.exception.integer_incumbent, bool(incumbent))
                self.assertEqual(caught.exception.solver_phase, 'solve_result')
        phases = {1: 'solve_result', 2: 'solve_exception', 3: 'candidate_enumeration',
                  4: 'integer_validation', 5: 'matrix_construction', 6: 'input_validation', 7: 'solver_import'}
        for phase, label in phases.items():
            with patch('tools.flash_next_stage4_aggregated_milp_plan.subprocess.Popen',
                       return_value=FakeProcess(b'D' + bytes((255, 2, phase)))):
                with self.assertRaises(AggregatedMilpUnknown) as caught:
                    solve_aggregated_node_milp(rows, node=0, iteration=1)
                self.assertIsNone(caught.exception.solver_status)
                self.assertIsNone(caught.exception.integer_incumbent)
                self.assertEqual(caught.exception.solver_phase, label)
        with patch('tools.flash_next_stage4_aggregated_milp_plan.subprocess.Popen',
                   return_value=FakeProcess(b'D' + bytes((2, 0, 99)))):
            with self.assertRaises(MilpPlanUnknown) as caught:
                solve_aggregated_node_milp(rows, node=0, iteration=1)
            self.assertEqual(caught.exception.code, 'invalid_solution')

    def test_probe_emits_only_whitelisted_solver_diagnostics(self):
        capture = io.StringIO()
        error = AggregatedMilpUnknown('solver_timeout_or_unproven', solver_status=2,
                                      integer_incumbent=False, solver_phase='solve_result')
        with patch('sys.stdout', capture), patch.object(geometry_probe, '_run', side_effect=error):
            self.assertEqual(geometry_probe.main(), 1)
        result = json.loads(capture.getvalue())
        self.assertEqual((result['solver_status'], result['integer_incumbent'], result['solver_phase']),
                         (2, False, 'solve_result'))
        self.assertEqual(result['matches_current_capture'], 'NOT_VERIFIED')
        self.assertNotIn('synthetic', capture.getvalue())

    def test_hard_wall_clock_kills_only_owned_solver_process(self):
        real_popen = subprocess.Popen
        children = []
        def sleep_worker(_argv, **kwargs):
            child = real_popen([sys.executable, '-I', '-B', '-c', 'import time; time.sleep(30)'], **kwargs)
            children.append(child)
            return child
        start = time.monotonic()
        with patch('tools.flash_next_stage4_aggregated_milp_plan.subprocess.Popen', side_effect=sleep_worker):
            with self.assertRaises(MilpPlanUnknown) as caught:
                solve_aggregated_node_milp(repeated_witness(), node=0, iteration=1, max_seconds=1)
        self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertLess(time.monotonic() - start, 5)


if __name__ == '__main__':
    unittest.main()
