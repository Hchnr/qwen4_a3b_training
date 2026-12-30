"""Synthetic control-path fault and privacy tests, with no dataset access."""
import subprocess
from types import SimpleNamespace
import sys
import unittest

from tools.flash_next_stage4_fresh_node_supervisor import SafeProgress, _terminate, resource_fault, process_tree_usage


def event(progress, now, name, **fields):
    progress.feed({'event': name, 'stamp_ns': int(now * 1e9), **fields}, now)


def complete(progress):
    event(progress, 1, 'startup')
    for rank in range(8):
        event(progress, 2 + rank * 2, 'source_started', source_rank=rank)
        event(progress, 3 + rank * 2, 'source_done', source_rank=rank, elapsed_ns=1, peak_process_rss_bytes=1)
    event(progress, 18, 'plan_started')
    event(progress, 19, 'plan_done')
    event(progress, 20, 'validate_started')
    event(progress, 21, 'validate_done')


class NodeSupervisorTest(unittest.TestCase):
    def test_success_event_chain_is_strict_and_safe(self):
        p = SafeProgress(0)
        complete(p)
        result = {'status': 'PASS', 'source_rank_count': 8, 'source_packs': 32, 'aprime_packs': 32,
                  'b_packs': 24, 'complete_occurrence_coverage': True, 'rank_order_preserved': True,
                  'actual_tensor_hashes_verified': True, 'no_truncation_verified': True,
                  'loss_counts_match': True, 'fetch_cache_enabled': True, 'gpu_used': False,
                  'model_weights_loaded': False, 'mfu': None, 'preparation_elapsed_ns': 1}
        event(p, 22, 'result', result=result)
        self.assertEqual((p.phase, p.completed, p.result['status']), ('result', 8, 'PASS'))
        self.assertEqual(len(p.metrics), 8)

    def test_rejects_private_payload_order_mismatch_and_late_events(self):
        p = SafeProgress(0)
        event(p, 1, 'startup')
        with self.assertRaises(ValueError):
            event(p, 2, 'source_started', source_rank=1)
        with self.assertRaises(ValueError):
            event(p, 2, 'source_started', source_rank=0, raw_sample='PRIVATE')
        event(p, 2, 'source_started', source_rank=0)
        self.assertTrue(p.expired(183))
        with self.assertRaises(ValueError):
            event(p, 183, 'source_done', source_rank=0, elapsed_ns=1, peak_process_rss_bytes=1)
        self.assertNotIn('PRIVATE', repr(p.metrics))

    def test_failure_result_requires_fixed_fields_and_no_raw_exception(self):
        p = SafeProgress(0)
        event(p, 1, 'startup')
        result = {'status': 'INCOMPLETE', 'phase': 'source_provider', 'error_code': 'source_provider_failed',
                  'error_type': 'ValueError', 'plan_code': 'not_available', 'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}
        with self.assertRaises(ValueError):
            event(p, 2, 'result', result={**result, 'message': 'PRIVATE'})
        event(p, 2, 'result', result=result)
        self.assertEqual(p.result['status'], 'INCOMPLETE')

    def test_solver_protocol_and_combined_process_tree_rss(self):
        p = SafeProgress(0)
        event(p, 1, 'startup')
        for rank in range(8):
            event(p, 2 + rank * 2, 'source_started', source_rank=rank)
            event(p, 3 + rank * 2, 'source_done', source_rank=rank, elapsed_ns=1, peak_process_rss_bytes=1)
        event(p, 18, 'plan_started')
        event(p, 19, 'milp_started')
        event(p, 20, 'milp_done', elapsed_ns=10**9)
        event(p, 21, 'plan_done')
        self.assertTrue(p.milp_used)
        self.assertEqual(p.milp_elapsed_ns, 10**9)
        def fake(rss, read):
            return SimpleNamespace(is_running=lambda: True, memory_info=lambda: SimpleNamespace(rss=rss),
                                   io_counters=lambda: SimpleNamespace(read_bytes=read))
        rss, read = process_tree_usage([fake(3 << 30, 1), fake(6 << 30, 2)])
        self.assertEqual(read, 3)
        self.assertEqual(resource_fault(rss, read, 2, p, 22), 'rss_limit')

    def test_subreaper_cleans_only_its_orphan_descendant(self):
        code = """import subprocess,sys,time
from tools.flash_next_stage4_fresh_node_supervisor import _enable_subreaper,_drain_owned_children
_enable_subreaper()
child = subprocess.Popen([sys.executable,'-c','import subprocess,sys,time; subprocess.Popen([sys.executable,\"-c\",\"import time; time.sleep(30)\"]); time.sleep(0.2)'])
child.wait()
empty, signalled, reaped = _drain_owned_children(5)
assert empty and signalled >= 1 and reaped >= 1
"""
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_external_limits_and_owned_process_group_termination(self):
        p = SafeProgress(0)
        event(p, 1, 'startup')
        self.assertEqual(resource_fault((8 << 30) + 1, 0, 2, p, 2), 'rss_limit')
        self.assertEqual(resource_fault(0, (12 << 30) + 1, 2, p, 2), 'physical_read_limit')
        self.assertEqual(resource_fault(0, 0, 1201, p, 2), 'total_time_limit')
        self.assertEqual(resource_fault(0, 0, 2, p, 302), 'stage_time_limit')
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
        self.assertTrue(_terminate(child))
        self.assertIsNotNone(child.poll())


if __name__ == '__main__':
    unittest.main()
