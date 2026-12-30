import tempfile
import unittest
import os
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tools.flash_next_stage4_certificate_match_supervisor import MatchProgress
from tools import flash_next_stage4_certificate_match_supervisor as supervisor
from tools import flash_next_stage4_certificate_match_probe as probe
from tools.flash_next_stage4_match_locks import acquire_locks, lock_paths, release_locks


def emit(progress, t, event, **fields):
    progress.feed({'event': event, 'stamp_ns': int(t * 1e9), **fields}, t)


def source_done(progress):
    emit(progress, 1, 'startup')
    for rank in range(8):
        emit(progress, 2 + rank * 2, 'source_started', source_rank=rank)
        emit(progress, 3 + rank * 2, 'source_done', source_rank=rank, elapsed_ns=1, peak_process_rss_bytes=1)


class MatchGuardTest(unittest.TestCase):
    def test_valid_outcomes_and_failure_closed(self):
        for outcome in ('matched', 'not_matched'):
            p = MatchProgress(0)
            source_done(p)
            emit(p, 18, 'match_started')
            emit(p, 19, 'match_done')
            emit(p, 20, 'result', result={'match': outcome, 'independent_certificate_valid': True})
            self.assertEqual(p.result['match'], outcome)
        p = MatchProgress(0)
        emit(p, 1, 'startup')
        with self.assertRaises(ValueError):
            emit(p, 2, 'result', result={'match': 'matched', 'independent_certificate_valid': True})
        with self.assertRaises(ValueError):
            emit(p, 2, 'result', result={'match': 'unknown', 'independent_certificate_valid': False, 'private': 'secret'})
        emit(p, 2, 'result', result={'match': 'unknown', 'independent_certificate_valid': False})

    def test_missing_certificate_cannot_match(self):
        p = MatchProgress(0)
        source_done(p)
        emit(p, 18, 'match_started')
        emit(p, 19, 'match_done')
        with self.assertRaises(ValueError):
            emit(p, 20, 'result', result={'match': 'matched', 'independent_certificate_valid': False})
        with self.assertRaises(ValueError):
            emit(p, 19.1, 'match_done', sample='secret')

    def test_lock_contention_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(len(set(lock_paths(root))), 57)
            held = acquire_locks(root)
            try:
                with self.assertRaises(BlockingIOError):
                    acquire_locks(root)
            finally:
                release_locks(held)
            held = acquire_locks(root)
            release_locks(held)
            first = lock_paths(root)[0]
            first.unlink()
            first.symlink_to('/dev/null')
            with self.assertRaises(OSError):
                acquire_locks(root)

    def test_exception_does_not_release_locks_before_child_reaped(self):
        order = []
        child = SimpleNamespace(poll=lambda: None)
        def failed_run():
            supervisor._ACTIVE_CHILD = child
            raise RuntimeError('synthetic failure')
        def terminate(_):
            order.append('terminate')
        def drain():
            order.append('echild')
            return True, 0, 0
        with patch.object(supervisor.signal, 'signal'), \
             patch.object(supervisor, 'acquire_locks', return_value=[1]), \
             patch.object(supervisor, 'release_locks', side_effect=lambda _: order.append('unlock')), \
             patch.object(supervisor, '_local_admission'), \
             patch.object(supervisor, '_run_held', side_effect=failed_run), \
             patch.object(supervisor, '_terminate', side_effect=terminate), \
             patch.object(supervisor, '_drain_owned_children', side_effect=drain):
            try:
                with self.assertRaises(RuntimeError):
                    supervisor.main()
            finally:
                supervisor._ACTIVE_CHILD = None
        self.assertEqual(order, ['terminate', 'echild', 'unlock'])

    def test_probe_failure_outputs_only_fixed_safe_fields(self):
        for certificate_valid in (False, True):
            read_fd, write_fd = os.pipe()
            probe._CERTIFICATE_VALID = certificate_valid
            try:
                with patch.dict(os.environ, {'FRESH_MATCH_RESULT_FD': str(write_fd)}), \
                     patch.object(probe, '_run', side_effect=ValueError('private sample')):
                    self.assertEqual(probe.main(), 1)
                events = [json.loads(line) for line in os.read(read_fd, 65536).splitlines()]
                self.assertEqual(events[-1]['result'], {'match': 'unknown',
                    'independent_certificate_valid': certificate_valid})
                self.assertNotIn('private', repr(events))
            finally:
                os.close(read_fd)
                probe._CERTIFICATE_VALID = False

if __name__ == '__main__':
    unittest.main()
