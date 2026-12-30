"""Synthetic complete node planning and bounded control protocol, no real data."""
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage4_callback_bridge import fetch
from test_stage4_fresh_plan import sources
from tools import flash_next_stage4_fresh_node_probe as probe
from tools.flash_next_stage4_fresh_node_supervisor import SafeProgress
from tools.flash_next_stage4_milp_plan import MilpPlanUnknown, _UNKNOWN
from tools.flash_next_stage4_fresh_plan import NodePreparationMetrics, FreshPlanIssue, _PLAN_CODES, build_fresh_node


class FreshNodeProbeTest(unittest.TestCase):
    def test_synthetic_all_variant_repack_and_safe_event_stream(self):
        started = time.monotonic()
        progress = SafeProgress(started)
        read_fd, write_fd = os.pipe()
        settings = SimpleNamespace(data=SimpleNamespace(precompute_mrope=False, fetch_cache=True))
        base = SimpleNamespace(_sharders={}, _workers=(), schedule=SimpleNamespace(seed=0))
        plan = build_fresh_node(sources(), node=0, iteration=1)
        def prepare(*_args, **kwargs):
            send = kwargs['on_progress']
            for rank in range(8):
                send('source_started', rank, None, None)
                send('source_done', rank, 1, 1)
            send('plan_started', None, None, None)
            send('plan_done', None, None, None)
            return plan, NodePreparationMetrics((1,) * 8, (1,) * 8, 1)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}), \
             patch('qwen_sft.config.load_run_settings', return_value=settings), \
             patch('qwen_sft.data.action58.build_action58_loader', return_value=base), \
             patch('tools.flash_next_stage4_fresh_plan.rebuild_node_without_private_transport', prepare), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence',
                   side_effect=lambda *_args: SimpleNamespace(batch=fetch(None))):
            probe._send(write_fd, {'event': 'startup'})
            result = probe._run(write_fd)
            probe._send(write_fd, {'event': 'result', 'result': result})
        os.close(write_fd)
        raw = os.read(read_fd, 65536)
        os.close(read_fd)
        self.assertNotIn(b'synthetic', raw)
        for line in raw.splitlines():
            progress.feed(json.loads(line), time.monotonic())
        self.assertEqual((progress.phase, progress.completed), ('result', 8))
        self.assertTrue(progress.result['loss_counts_match'])
        self.assertEqual((progress.result['source_packs'], progress.result['b_packs']), (32, 24))


    def test_all_plan_failure_codes_are_safe_and_accepted(self):
        for code in sorted(_PLAN_CODES):
            with self.subTest(code=code):
                started = time.monotonic()
                progress = SafeProgress(started)
                read_fd, write_fd = os.pipe()
                def fail(_fd):
                    probe._PHASE = 'plan_started'
                    raise FreshPlanIssue(code)
                with patch.dict(os.environ, {'FRESH_NODE_RESULT_FD': str(write_fd)}), \
                     patch.object(probe, '_run', fail):
                    self.assertEqual(probe.main(), 1)
                raw = os.read(read_fd, 65536)
                os.close(read_fd)
                self.assertNotIn(b'synthetic', raw)
                for line in raw.splitlines():
                    progress.feed(json.loads(line), time.monotonic())
                self.assertEqual(progress.result['plan_code'], code)
                self.assertEqual(progress.result['error_type'], 'FreshPlanIssue')



    def test_all_solver_unknown_codes_are_safe_and_accepted(self):
        for code in sorted(_UNKNOWN):
            with self.subTest(code=code):
                progress = SafeProgress(time.monotonic())
                read_fd, write_fd = os.pipe()
                def fail(_fd):
                    probe._PHASE = 'milp_started'
                    raise MilpPlanUnknown(code)
                with patch.dict(os.environ, {'FRESH_NODE_RESULT_FD': str(write_fd)}), \
                     patch.object(probe, '_run', fail):
                    self.assertEqual(probe.main(), 1)
                raw = os.read(read_fd, 65536)
                os.close(read_fd)
                for line in raw.splitlines():
                    progress.feed(json.loads(line), time.monotonic())
                self.assertEqual(progress.result['plan_code'], code)
                self.assertEqual(progress.result['error_type'], 'MilpPlanUnknown')
                self.assertNotIn(b'synthetic', raw)



if __name__ == '__main__':
    unittest.main()
