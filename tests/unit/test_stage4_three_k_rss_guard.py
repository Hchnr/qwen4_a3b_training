import unittest
from unittest.mock import patch
from tools.flash_next_stage4_certificate_match import _IncrementalRssGuard


class IncrementalRssGuardTest(unittest.TestCase):
    def test_uses_capture_start_baseline_and_remembers_sampled_peak(self):
        values=iter((10<<30,11<<30,10<<30))
        with patch('tools.flash_next_stage4_certificate_match._current_process_rss_bytes',side_effect=lambda:next(values)), \
             patch.object(_IncrementalRssGuard,'_run'):
            guard=_IncrementalRssGuard()
            try:
                self.assertEqual(guard.value(),1<<30)
                self.assertEqual(guard.value(),1<<30)
            finally:guard.close()


if __name__=='__main__':unittest.main()
