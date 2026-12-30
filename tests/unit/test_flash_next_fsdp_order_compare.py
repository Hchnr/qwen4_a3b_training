import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('order_compare',
    Path(__file__).resolve().parents[2] / 'tools/flash_next_fsdp_order_compare.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def ev(name, kind, n):
    return {'name': name, 'kind': kind, 'parameter_elements': n}


class TestCompare(unittest.TestCase):
    def test_prefetch_overshoot_and_no_wrap(self):
        events = [ev('a', 'PRE_FORWARD', 4), ev('a', 'POST_ACCUMULATE_GRAD', 4),
                  ev('b', 'PRE_BACKWARD', 6), ev('c', 'PRE_FORWARD', 9)]
        self.assertEqual(mod.summarize_lookahead(events, None)['successor_count_histogram'], {0: 1, 1: 2})
        self.assertEqual(mod.summarize_lookahead(events, 0)['successor_count_histogram'], {0: 3})
        result = mod.summarize_lookahead(events, 7)
        self.assertEqual(result['largest_scheduled_elements_sum'], 15)
        self.assertEqual(result['largest_scheduled_example']['event_index'], 0)

    def test_complete_ranks_and_first_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for rank in range(2):
                record = {'schema_version': 1, 'rank': rank, 'world_size': 2,
                          'iteration': 1, 'prefetch_order': 'RECORDED',
                          'events': [ev('root', 'PRE_FORWARD', 10),
                                     ev('a' if rank == 0 else 'b', 'PRE_BACKWARD', 2)]}
                path = Path(tmp) / f'{rank}.json'
                path.write_text(json.dumps(record))
                paths.append(path)
            with self.assertRaisesRegex(ValueError, 'each WORLD rank'):
                mod.load_inputs(paths[:1])
            with self.assertRaisesRegex(ValueError, 'duplicate rank'):
                mod.load_inputs(paths + paths[:1])
            result = mod.analyze(mod.load_inputs(paths), [None, 0])
            self.assertFalse(result['all_events_match_rank0'])
            self.assertEqual(result['ranks']['1']['first_mismatch_index'], 1)
            self.assertEqual(len(result['ranks']['0']['sha256']), 64)


if __name__ == '__main__':
    unittest.main()
