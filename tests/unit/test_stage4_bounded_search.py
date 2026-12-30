"""Independent synthetic counterexamples and safe fixed planning codes."""
from dataclasses import replace
from collections import Counter
import unittest

from qwen_sft.data.loader import Candidate, Delivered
from tools.flash_next_stage4_fresh_plan import FreshPlanIssue, audit_fresh_node, build_fresh_node

# This is synthetic geometry: a witnessed feasible set of 24 2K packs.
WITNESS = [[304,265,1325],[271,478,825],[289,222,165],[1031,422],[1170,620],
 [428,225,236],[417,882],[1404,408],[587,805],[909,923],[375,690,790],
 [357,492,523],[763,404,203],[494,372,1166],[214,481,1263],[1020,544],
 [778,908],[923,838],[547,217,1102],[559,380,768],[457,568,319],
 [545,271,1213],[217,284,1299],[637,624,599]]


def make_source(bins):
    # Split 8 of the known feasible B bins; this yields exactly 32 valid A packs.
    groups = []
    for index, row in enumerate(bins):
        groups.extend(([row[0]], row[1:]) if index < 8 else (row,))
    assert len(groups) == 32 and all(group for group in groups)
    result = []
    for i, group in enumerate(groups):
        rank, slot = divmod(i, 4)
        samples = []
        for ordinal, length in enumerate(group):
            candidate = Candidate(slot * 3 + ordinal, 0, 0, 0, 0, ordinal, 0)
            samples.append(Delivered(rank, candidate, 'synthetic', 0,
                {'sequence_length': length, 'vision_tokens': 0, 'supervised_tokens': 1}, (), 0))
        length = sum(group)
        result.append(Delivered(rank, replace(samples[0].candidate, global_id=slot), 'synthetic', 0,
            {'sequence_length': length, 'vision_tokens': 0, 'supervised_tokens': len(group),
             'physical_sequence_length': 2048, 'padding_tokens': 2048 - length}, (), 0, tuple(samples)))
    return tuple(result)


class BoundedSearchTest(unittest.TestCase):
    def test_first_fit_misses_known_feasible_63_sample_case_bounded_search_finds_it(self):
        rows = make_source(WITNESS)
        self.assertEqual(sum(len(row.samples) for row in rows), 63)
        self.assertEqual(len(WITNESS), 24)
        self.assertTrue(all(2 <= len(row) <= 3 and sum(row) <= 2048 for row in WITNESS))
        with self.assertRaises(FreshPlanIssue) as first:
            build_fresh_node(rows, node=0, iteration=1, max_search_attempts=1)
        self.assertEqual(first.exception.code, 'search_exhausted')  # unknown, not infeasible
        plan = build_fresh_node(rows, node=0, iteration=1)
        self.assertTrue(audit_fresh_node(plan))
        original = {(p.rank, p.global_id, i): sample for p in rows for i, sample in enumerate(p.samples)}
        expected = Counter({ident: 1 for ident in original})
        for target in (plan.aprime, plan.b):
            got = Counter(ident for rank in target for pack in rank for ident in pack)
            self.assertEqual(got, expected)
            for rank in target:
                for pack in rank:
                    self.assertTrue(1 <= len(pack) <= 3)
                    self.assertLessEqual(sum(original[ident].trace['sequence_length'] for ident in pack), 2048)
                    self.assertLessEqual(sum(original[ident].trace['vision_tokens'] for ident in pack), 730)
        self.assertTrue(all(len(rank) == 3 for rank in plan.b))
        self.assertTrue(all(len(rank) == 4 for rank in plan.aprime))
        for a, b in zip(plan.aprime, plan.b, strict=True):
            self.assertEqual([ident for pack in a for ident in pack], [ident for pack in b for ident in pack])
        self.assertEqual(plan.b, build_fresh_node(rows, node=0, iteration=1).b)

    def test_timeout_exhaustion_and_provable_capacity_are_distinct(self):
        rows = make_source(WITNESS)
        with self.assertRaises(FreshPlanIssue) as timeout:
            build_fresh_node(rows, node=0, iteration=1, max_search_seconds=0)
        self.assertEqual(timeout.exception.code, 'search_timeout')
        with self.assertRaises(FreshPlanIssue) as config:
            build_fresh_node(rows, node=0, iteration=1, max_search_attempts=0)
        self.assertEqual(config.exception.code, 'search_configuration')
        impossible = []
        for row in rows:
            sample = replace(row.samples[0], trace={'sequence_length': 1800, 'vision_tokens': 0,
                                                    'supervised_tokens': 1})
            impossible.append(replace(row, samples=(sample,), trace={'sequence_length': 1800,
                'vision_tokens': 0, 'supervised_tokens': 1, 'physical_sequence_length': 2048, 'padding_tokens': 248}))
        with self.assertRaises(FreshPlanIssue) as infeasible:
            build_fresh_node(tuple(impossible), node=0, iteration=1)
        self.assertEqual(infeasible.exception.code, 'geometry_infeasible')

    def test_vision_capacity_exhaustion_remains_unknown(self):
        rows = make_source(WITNESS)
        # 63 samples with 300 vision tokens cannot fit 24 bins at 730.
        # The elementary total bound detects this before search.
        changed = []
        for row in rows:
            samples = tuple(replace(sample, trace={**sample.trace, 'vision_tokens': min(300, sample.trace['sequence_length'])})
                            for sample in row.samples)
            changed.append(replace(row, samples=samples, trace={**row.trace,
                'vision_tokens': sum(sample.trace['vision_tokens'] for sample in samples)}))
        with self.assertRaises(FreshPlanIssue) as caught:
            build_fresh_node(tuple(changed), node=0, iteration=1)
        self.assertEqual(caught.exception.code, 'geometry_infeasible')
        # 250 each passes the coarse total bound but no 3-document target
        # pack fits. Exhaustion is not represented as a proof of infeasibility.
        changed = []
        for row in rows:
            samples = tuple(replace(sample, trace={**sample.trace, 'vision_tokens': min(250, sample.trace['sequence_length'])})
                            for sample in row.samples)
            changed.append(replace(row, samples=samples, trace={**row.trace,
                'vision_tokens': sum(sample.trace['vision_tokens'] for sample in samples)}))
        with self.assertRaises(FreshPlanIssue) as caught:
            build_fresh_node(tuple(changed), node=0, iteration=1)
        self.assertEqual(caught.exception.code, 'search_exhausted')

    def test_duplicate_and_missing_source_have_fixed_safe_codes(self):
        rows = make_source(WITNESS)
        for changed, expected in ((rows[:-1], 'source_envelope'), (rows[:-1] + (rows[0],), 'source_identity')):
            with self.subTest(expected=expected), self.assertRaises(FreshPlanIssue) as caught:
                build_fresh_node(changed, node=0, iteration=1)
            self.assertEqual(caught.exception.code, expected)
            self.assertNotIn('synthetic', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
