"""Safe-stage result contract; no real data and no process creation."""
import json
import os
import unittest
from unittest.mock import patch

from tools import flash_next_stage4_fresh_single_probe as probe
from tools.flash_next_stage4_fresh_single_supervisor import sanitize_result


class ProbeResultTest(unittest.TestCase):
    def test_every_failure_phase_has_only_safe_structured_fields(self):
        for phase in sorted(probe._PHASES):
            with self.subTest(phase=phase):
                read_fd, write_fd = os.pipe()
                def failing():
                    probe._mark(phase)
                    raise ValueError('PRIVATE /secret/path sample ids and raw data')
                probe._CHECKS.update(source_binding_passed=False, source_capture_passed=False)
                with patch.dict(os.environ, {'FRESH_PROBE_RESULT_FD': str(write_fd)}), \
                     patch.object(probe, '_run', failing):
                    self.assertEqual(probe.main(), 1)
                payload = os.read(read_fd, 4096)
                os.close(read_fd)
                record = json.loads(payload)
                self.assertEqual(sanitize_result(payload), record)
                self.assertIsNone(sanitize_result(json.dumps({**record, 'raw_sample': 'PRIVATE'})))
                self.assertIsNone(sanitize_result(json.dumps({**record, 'phase': '/secret/path'})))
                self.assertEqual(record['phase'], phase)
                self.assertEqual(record['error_code'], phase + '_failed')
                self.assertEqual(record['error_type'], 'ValueError')
                self.assertNotIn('PRIVATE', payload.decode())
                self.assertNotIn('/secret', payload.decode())
                self.assertFalse(record['source_binding_passed'])
                self.assertFalse(record['source_capture_passed'])

    def test_completed_source_capture_is_reported_on_later_failure(self):
        read_fd, write_fd = os.pipe()
        def failing_after_capture():
            probe._CHECKS.update(source_binding_passed=True, source_capture_passed=True)
            probe._mark('rebuild_baseline')
            raise ValueError('PRIVATE')
        with patch.dict(os.environ, {'FRESH_PROBE_RESULT_FD': str(write_fd)}), \
             patch.object(probe, '_run', failing_after_capture):
            self.assertEqual(probe.main(), 1)
        record = json.loads(os.read(read_fd, 4096))
        os.close(read_fd)
        self.assertTrue(record['source_capture_passed'])
        self.assertEqual(record['error_code'], 'rebuild_baseline_failed')


if __name__ == '__main__':
    unittest.main()
