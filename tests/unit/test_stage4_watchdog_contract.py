"""CPU-only tests for the preregistered watchdog acceptance rule."""
import unittest

from tools.flash_next_stage4_nccl_probe_supervisor import watchdog_contract


class WatchdogContract(unittest.TestCase):
    def setUp(self):
        self.cleanup = {'health_abort': False, 'timed_out': False, 'interrupted': False,
                        'tree_empty_echild': True, 'adopted_children_signalled': 0}
        self.log = ('[Rank 0] Watchdog caught collective operation timeout: '
                    'WorkNCCL(SeqNum=2, Timeout(ms)=8000) ran for 8061 milliseconds\n'
                    'rank : 0 (local_rank: 0)\nexitcode : -6\n')

    def test_valid_native_watchdog_death_and_cleanup(self):
        result, elapsed = watchdog_contract(1, self.cleanup, self.log, 0, 10_000_000_000)
        self.assertTrue(result)
        self.assertEqual(elapsed, 10.0)

    def test_supervisor_intervention_never_passes(self):
        for key in ('health_abort', 'timed_out', 'interrupted'):
            cleanup = {**self.cleanup, key: True}
            self.assertFalse(watchdog_contract(1, cleanup, self.log, 0, 10_000_000_000)[0])
        self.assertFalse(watchdog_contract(1, {**self.cleanup, 'adopted_children_signalled': 1},
                                           self.log, 0, 10_000_000_000)[0])

    def test_late_incomplete_or_wrong_failure_never_passes(self):
        for log in (self.log.replace('8061', '7999'), self.log.replace('8061', '9001'),
                    self.log.replace('rank : 0', 'rank : 1'), self.log.replace('-6', '-15'), ''):
            self.assertFalse(watchdog_contract(1, self.cleanup, log, 0, 10_000_000_000)[0])
        self.assertFalse(watchdog_contract(1, self.cleanup, self.log, 0, 12_000_000_001)[0])
        self.assertFalse(watchdog_contract(1, self.cleanup, self.log, None, 10_000_000_000)[0])
        self.assertFalse(watchdog_contract(0, self.cleanup, self.log, 0, 10_000_000_000)[0])


if __name__ == '__main__':
    unittest.main()
