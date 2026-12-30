import json
from pathlib import Path
import tempfile
import unittest

from tools.flash_next_optimizer_capacity import summarize_rank_logs


def _write(directory, rank, n, *, inner_rank=None, repeat=False):
    e = {'phase': 'initialize_complete', 'rank': rank if inner_rank is None else inner_rank,
         'allocated_bytes': {'master': n, 'exp_avg': n, 'exp_avg_sq': n}}
    (directory / f'rank_{rank:05d}.jsonl').write_text(json.dumps(e) + '\n' + (json.dumps(e)+'\n' if repeat else ''))


class CapacityAuditTest(unittest.TestCase):
    def test_capacity_uses_sum_of_all_origins_not_one_eighth(self):
        with tempfile.TemporaryDirectory() as root:
            n0, n1 = Path(root)/'a', Path(root)/'b'
            n0.mkdir(); n1.mkdir()
            for r in range(8):
                _write(n0 if r < 4 else n1, r, 16)
            out = summarize_rank_logs([n0, n1], gpu_capacity_mib=1, expected_world=8)
            self.assertEqual(out['optimizer_elements_total'], 32)
            self.assertEqual(out['optimizer_three_arrays_bytes_total'], 8 * 3 * 16)
            self.assertEqual([x['three_arrays_bytes'] for x in out['nodes']], [4 * 3 * 16] * 2)
            self.assertIn('do not prove', out['caveat'])

    def test_missing_duplicate_and_mismatched_ranks_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            _write(p, 0, 16)
            with self.assertRaisesRegex(ValueError, 'inventory'):
                summarize_rank_logs([p], 1, 2)
            _write(p, 1, 16, inner_rank=0)
            with self.assertRaisesRegex(ValueError, 'matching'):
                summarize_rank_logs([p], 1, 2)
            _write(p, 1, 16, repeat=True)
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                summarize_rank_logs([p], 1, 2)
            _write(p, 1, 16)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                summarize_rank_logs([p, p], 1, 2)


if __name__ == '__main__':
    unittest.main()
