"""Node-local training step evidence is independent from watcher heartbeat."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[2] / 'tools/experimental/diagnostic_supervision/progress_watch.py'
spec = importlib.util.spec_from_file_location('supervised_progress', PATH)
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


class RankProgressTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self.tmp.name)
        self.tracker = watch.RankProgress(self.directory, 0, 100, 30)

    def tearDown(self): self.tmp.cleanup()

    def trace(self, rank, step):
        (self.directory / f'dp_rank_{rank:05d}.jsonl').write_text(json.dumps({
            'rank': rank, 'iteration': step, 'optimizer_step': step}) + '\n')

    def test_fresh_initialization_never_claims_all_rank_stall(self):
        self.assertEqual(self.tracker.poll(100)['status'], 'INITIALIZING_UNKNOWN')
        self.assertEqual(self.tracker.poll(145)['status'], 'INITIALIZING_UNKNOWN')
        self.trace(0, 1)
        result = self.tracker.poll(160)
        self.assertEqual(result['status'], 'INITIALIZING_UNKNOWN')
        self.assertIsNone(result['minimum_step'])
        self.assertEqual(self.tracker.poll(220)['status'], 'INITIALIZING_UNKNOWN')

    def test_all_ranks_stuck_requires_two_samples_after_timeout(self):
        for rank in range(8): self.trace(rank, 1)
        self.assertEqual(self.tracker.poll(100)['status'], 'OBSERVING')
        result = self.tracker.poll(130)
        self.assertEqual(result['status'], 'OBSERVING')
        self.assertEqual(result['confirmations'], 1)
        result = self.tracker.poll(145)
        self.assertEqual(result['status'], 'RANK_NO_PROGRESS')
        self.assertEqual(result['minimum_step'], 1)
        self.assertEqual(result['maximum_step'], 1)

    def test_rank_lag_is_not_all_rank_stall(self):
        for rank in range(8): self.trace(rank, 1)
        self.tracker.poll(100)
        self.trace(0, 2)
        result = self.tracker.poll(145)
        self.assertEqual(result['status'], 'OBSERVING')
        self.assertEqual((result['minimum_step'], result['maximum_step']), (1, 2))
        self.assertEqual(result['slow_ranks'], list(range(1, 8)))

    def test_missing_trace_is_unknown_not_all_rank_stall(self):
        for rank in range(8): self.trace(rank, 1)
        self.tracker.poll(100)
        (self.directory / 'dp_rank_00001.jsonl').unlink()
        self.tracker.poll(130)
        self.assertEqual(self.tracker.poll(145)['status'], 'RANK_PROGRESS_UNAVAILABLE')


if __name__ == '__main__': unittest.main()
