"""Exact LP dual certificates over synthetic geometry only."""
import os
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from tools.flash_next_stage4_lp_bound import _patterns, _verify_exact, solve_lp_lower_bound
from tools.flash_next_stage4_milp_plan import MilpPlanUnknown
from tools.flash_next_stage4_lp_certificate_verify import verify_certificate


class ExactLpBoundTest(unittest.TestCase):
    def test_integer_proof_and_insufficient_or_forged_dual(self):
        types = ((1200, 0, 32),)
        patterns = _patterns(types, deadline=time.monotonic() + 5, max_patterns=100)
        self.assertEqual(_verify_exact(types, patterns, [1], 1).status, 'PROVEN_GT_24')
        types = ((1024, 0, 48),)
        patterns = _patterns(types, deadline=time.monotonic() + 5, max_patterns=100)
        self.assertEqual(_verify_exact(types, patterns, [1], 2).status, 'UNKNOWN')
        with self.assertRaises(MilpPlanUnknown) as caught:
            _verify_exact(types, patterns, [1], 1)
        self.assertEqual(caught.exception.code, 'invalid_solution')

    def test_standalone_certificate_rejects_missing_pattern_and_forgery(self):
        cert = {'schema':'redacted-lp-bound-v1', 'scope':'historical redacted geometry only',
                'matches_current_capture':False, 'types':[[1200,0,32]], 'scale':1,
                'weights':[1], 'numerator':32}
        self.assertEqual(verify_certificate(cert, [[0]])['proved_at_least_bins'], 25)
        for bad, patterns in ((cert, []), ({**cert, 'weights':[0]}, [[0]]),
                              ({**cert, 'matches_current_capture':True}, [[0]]),
                              ({**cert, 'numerator':31}, [[0]])):
            with self.assertRaises(ValueError):
                verify_certificate(bad, patterns)
        # A valid 2-document pattern makes this claimed weight invalid.
        paired = {**cert, 'types':[[1024,0,48]], 'numerator':48}
        with self.assertRaises(ValueError):
            verify_certificate(paired, [[0], [0,0]])

    def test_actual_pinned_highs_proof_and_unknown(self):
        venv = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
        with patch('tools.flash_next_stage4_lp_bound.sys.executable', venv):
            try:
                proved = solve_lp_lower_bound([(1200, 0)] * 32, max_seconds=15)
                insufficient = solve_lp_lower_bound([(1024, 0)] * 48, max_seconds=15)
            except MilpPlanUnknown as exc:
                if exc.code == 'solver_version_mismatch' and os.environ.get('REQUIRE_PINNED_SCIPY') != '1':
                    self.skipTest('control image SciPy differs; pinned worker test is required')
                raise
        self.assertEqual(proved.status, 'PROVEN_GT_24')
        self.assertGreater(proved.numerator, 24 * proved.denominator)
        self.assertEqual(insufficient.status, 'UNKNOWN')

    def test_configuration_timeout_and_candidate_budget(self):
        with self.assertRaises(MilpPlanUnknown) as caught:
            solve_lp_lower_bound([(1200, 0)] * 32, max_seconds=0)
        self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
        with self.assertRaises(MilpPlanUnknown) as caught:
            solve_lp_lower_bound([(100, 0)] * 32, max_patterns=1)
        self.assertEqual(caught.exception.code, 'candidate_budget')
        with self.assertRaises(MilpPlanUnknown):
            solve_lp_lower_bound([(1200, 0)] * 31)

    def test_external_timeout_kills_owned_solver(self):
        real = subprocess.Popen
        children = []
        def sleeper(_argv, **kwargs):
            child = real([sys.executable, '-I', '-B', '-c', 'import time; time.sleep(30)'], **kwargs)
            children.append(child)
            return child
        started = time.monotonic()
        with patch('tools.flash_next_stage4_lp_bound.subprocess.Popen', side_effect=sleeper):
            with self.assertRaises(MilpPlanUnknown) as caught:
                solve_lp_lower_bound([(1200, 0)] * 32, max_seconds=1)
        self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertLess(time.monotonic() - started, 5)


if __name__ == '__main__':
    unittest.main()
