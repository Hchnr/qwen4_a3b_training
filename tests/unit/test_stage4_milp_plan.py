"""Optional solver contracts; synthetic geometry only, no real source data."""
from dataclasses import replace
from pathlib import Path
import os
import struct
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage4_fresh_plan import sources
from test_stage4_bounded_search import WITNESS, make_source
from tools.flash_next_stage4_fresh_plan import FreshPlanIssue, audit_fresh_node
from tools.flash_next_stage4_milp_plan import MilpPlanUnknown, solve_fresh_node_milp


def source_singletons(length=1024):
    rows = []
    for row in sources():
        sample = replace(row.samples[0], trace={**row.samples[0].trace,
                                                'sequence_length': length, 'vision_tokens': 0})
        rows.append(replace(row, samples=(sample,), trace={**row.trace, 'sequence_length': length,
            'vision_tokens': 0, 'supervised_tokens': 50, 'padding_tokens': 2048 - length}))
    return tuple(rows)


class FakeProcess:
    def __init__(self, output=b'U', *, timeout=False):
        self.output, self.timeout, self.returncode, self.killed, self.calls = output, timeout, 0, False, 0
    def communicate(self, *_args, **_kwargs):
        self.calls += 1
        self.payload = _args[0] if _args else None
        if self.timeout and self.calls == 1:
            raise subprocess.TimeoutExpired('synthetic', 1)
        return (self.output, None)
    def kill(self):
        self.killed = True


class MilpPlanTest(unittest.TestCase):
    def test_actual_highs_easy_feasible_solution_is_independently_verified(self):
        venv = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
        with patch('tools.flash_next_stage4_milp_plan.sys.executable', venv):
            try:
                plan = solve_fresh_node_milp(source_singletons(), node=0, iteration=1, max_seconds=15)
            except MilpPlanUnknown as exc:
                if exc.code == 'solver_version_mismatch' and os.environ.get('REQUIRE_PINNED_SCIPY') != '1':
                    self.skipTest('control image SciPy differs; pinned worker test is required')
                raise
        self.assertTrue(audit_fresh_node(plan))
        self.assertTrue(all(len(rank) == 3 for rank in plan.b))
        self.assertTrue(all(len(rank) == 4 for rank in plan.aprime))

    def test_exact_capacity_impossibility_and_source_identity(self):
        with self.assertRaises(FreshPlanIssue) as caught:
            solve_fresh_node_milp(source_singletons(1800), node=0, iteration=1)
        self.assertEqual(caught.exception.code, 'geometry_infeasible')
        rows = source_singletons()
        for bad in (rows[:-1], rows[:-1] + (rows[0],)):
            with self.assertRaises(FreshPlanIssue):
                solve_fresh_node_milp(bad, node=0, iteration=1)

    def test_budget_timeout_and_unverified_solver_status_are_unknown(self):
        rows = make_source(WITNESS)
        with self.assertRaises(MilpPlanUnknown) as caught:
            solve_fresh_node_milp(rows, node=0, iteration=1, max_seconds=0)
        self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
        with self.assertRaises(MilpPlanUnknown) as caught:
            solve_fresh_node_milp(rows, node=0, iteration=1, max_candidates=1)
        self.assertEqual(caught.exception.code, 'candidate_budget')
        fake = FakeProcess(timeout=True)
        with patch('tools.flash_next_stage4_milp_plan.subprocess.Popen', return_value=fake):
            with self.assertRaises(MilpPlanUnknown) as caught:
                solve_fresh_node_milp(rows, node=0, iteration=1, max_seconds=10)
        self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
        self.assertTrue(fake.killed)
        for output, code in ((b'U', 'solver_timeout_or_unproven'), (b'N', 'solver_unavailable'), (b'V', 'solver_version_mismatch')):
            with patch('tools.flash_next_stage4_milp_plan.subprocess.Popen', return_value=FakeProcess(output)):
                with self.assertRaises(MilpPlanUnknown) as caught:
                    solve_fresh_node_milp(rows, node=0, iteration=1, max_seconds=10)
                self.assertEqual(caught.exception.code, code)

    def test_pipe_contains_only_bounded_binary_geometry_and_no_files(self):
        fake = FakeProcess(b'U')
        with patch('tools.flash_next_stage4_milp_plan.subprocess.Popen', return_value=fake) as popen:
            with self.assertRaises(MilpPlanUnknown):
                solve_fresh_node_milp(source_singletons(), node=0, iteration=1, max_seconds=10)
        kwargs = popen.call_args.kwargs
        self.assertIs(kwargs['stdin'], subprocess.PIPE)
        self.assertIs(kwargs['stdout'], subprocess.PIPE)
        self.assertIs(kwargs['stderr'], subprocess.DEVNULL)
        self.assertEqual(kwargs['env']['OMP_NUM_THREADS'], '1')
        self.assertEqual(kwargs['env']['OPENBLAS_NUM_THREADS'], '1')
        self.assertLessEqual(len(fake.payload), 4096)
        self.assertNotIn(b'synthetic', fake.payload)
        self.assertNotIn(b'/share-', fake.payload)

    def test_actual_hard_wall_clock_kills_owned_solver_child(self):
        real_popen = subprocess.Popen
        children = []
        def sleeping_worker(_argv, **kwargs):
            child = real_popen([sys.executable, '-I', '-B', '-c', 'import time; time.sleep(30)'], **kwargs)
            children.append(child)
            return child
        start = time.monotonic()
        with patch('tools.flash_next_stage4_milp_plan.subprocess.Popen', side_effect=sleeping_worker):
            with self.assertRaises(MilpPlanUnknown) as caught:
                solve_fresh_node_milp(source_singletons(), node=0, iteration=1, max_seconds=1)
        self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertLess(time.monotonic() - start, 5)

    def test_forged_duplicate_or_missing_occurrences_are_rejected(self):
        rows = source_singletons()
        for indexes in ([0] * 24, list(range(24))):
            forged = b'O' + struct.pack('!24I', *indexes)
            with patch('tools.flash_next_stage4_milp_plan.subprocess.Popen', return_value=FakeProcess(forged)):
                with self.assertRaises(MilpPlanUnknown) as caught:
                    solve_fresh_node_milp(rows, node=0, iteration=1, max_seconds=10)
                self.assertEqual(caught.exception.code, 'invalid_solution')


if __name__ == '__main__':
    unittest.main()
