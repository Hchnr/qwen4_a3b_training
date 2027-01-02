import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from qwen_sft.data.bfd import BFDLoader, open_bfd_plan, write_bfd_plan
from qwen_sft.data.loader import Fetched


class DialogueBFDTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'plan'
        self.lengths = [[7] * 16, [3] * 4]
        self.images = [[True] * 16, [False] * 4]
        self.layout = dict(identity={'release': 'action-v1.1', 'encoder': 'qwen38-v1'},
                           dp_size=2, accumulation=2, budget=16, segment_alignment=4)
        self.digest = self.write(self.path)

    def write(self, path):
        return write_bfd_plan(path, lengths=self.lengths, ratios=[80, 20],
                              image_flags=self.images, epochs=2, **self.layout)

    def open(self, **changes):
        args = dict(self.layout, expected_sha256=self.digest)
        return open_bfd_plan(self.path, **(args | changes))

    def fetch(self, source, row):
        length = self.lengths[source][row]
        sample = SimpleNamespace(
            lengths=SimpleNamespace(physical=length),
            image_grid_thw=np.ones((int(self.images[source][row]), 3)),
        )
        return Fetched(sample, f'{source}:{row}', 0, {}, length)

    @staticmethod
    def collate(samples):
        count = sum(sample.batch.image_grid_thw.shape[0] for sample in samples)
        return SimpleNamespace(input_ids=np.zeros((1, 16)), image_grid_thw=np.ones((count, 3))), {}

    def loader(self, plan, **opts):
        kwargs = dict(dp_rank=0, fetch=self.fetch, collate=self.collate)
        return BFDLoader(plan, **(kwargs | opts))

    def test_plan_has_all_rows_aligned_and_vision_on_every_rank(self):
        plan = self.open()
        self.assertEqual(plan.meta['ratios'], [4, 1])
        self.assertEqual(plan.meta['counts_per_epoch'], [16, 4])
        self.assertEqual(self.write(Path(self.tmp.name) / 'repro'), self.digest)
        for epoch in range(2):
            rows = plan.docs[epoch * 20:(epoch + 1) * 20]
            self.assertEqual(sorted(map(tuple, rows[:, :2])),
                             [(0, i) for i in range(16)] + [(1, i) for i in range(4)])
        for slot in range(plan.updates * 2):
            for rank in range(2):
                pack = plan.pack(slot, rank)
                self.assertLessEqual(sum(row[2] + (-row[2] % 4) for row in pack), 16)
                self.assertTrue(any(row[3] for row in pack))

    def test_resume_commits_only_completed_optimizer_updates(self):
        plan = self.open()
        original = self.loader(plan, workers=4, prefetch=2)
        restored = self.loader(plan)
        try:
            next(original)
            with self.assertRaises(RuntimeError):
                original.save_state()
            with self.assertRaises(RuntimeError):
                original.commit_update(1)
            next(original)
            original.commit_update(1)
            saved = original.save_state()
            self.assertEqual(saved['committed_global_id'], 1)
            with self.assertRaisesRegex(ValueError, 'resume cursor'):
                restored.restore_state(saved | {'dp_rank': 1})
            restored.restore_state(saved)
            next(original)
            next(restored)
            self.assertEqual(original.pending, restored.pending)
            next(original)
            next(restored)
            self.assertEqual(original.commit_update(2), restored.commit_update(2))
        finally:
            original.close()
            restored.close()

    def test_prefetched_collation_matches_serial_across_epoch_and_resume(self):
        from threading import current_thread

        plan = self.open()
        calls = []

        def collate(samples):
            calls.append(current_thread().name)
            return self.collate(samples)

        fast = self.loader(plan, workers=2, prefetch=3, prefetch_collate=True, collate=collate)
        serial = self.loader(plan)
        self.addCleanup(serial.close)
        self.addCleanup(fast.close)
        for step in range(1, plan.updates + 1):
            for _ in range(fast.grad_accumulation):
                self.assertEqual(next(fast).input_ids.shape, next(serial).input_ids.shape)
                self.assertEqual(fast.pending, serial.pending)
            self.assertEqual(fast.commit_update(step), serial.commit_update(step))
            self.assertEqual(fast.save_state(), serial.save_state())
            if step == 1:
                state = fast.save_state()
                fast.close()
                fast = self.loader(plan, workers=1, prefetch=3, prefetch_collate=True, collate=collate)
                self.addCleanup(fast.close)
                fast.restore_state(state)
        self.assertTrue(calls and all(name.startswith("dialogue-collate") for name in calls))

    def test_prefetch_error_does_not_commit_an_incomplete_batch(self):
        plan = self.open()
        def fail(_):
            raise ValueError("test collation failure")
        loader = self.loader(plan, workers=1, prefetch=2, prefetch_collate=True, collate=fail)
        with self.assertRaisesRegex(ValueError, "test collation failure"):
            next(loader)
        self.assertEqual(loader.pending, ())
        self.assertEqual(loader.iteration, 0)
        self.assertIsNone(loader._collator)

    def test_old_recipe_and_modified_plan_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'release, encoder'):
            self.open(identity={'release': 'action-v1.0', 'encoder': 'qwen38-v1'})
        with self.assertRaisesRegex(ValueError, 'topology'):
            self.open(dp_size=4)
        path = self.path / 'plan.json'
        meta = json.loads(path.read_text())
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'pinned plan'):
            self.open(expected_sha256=self.digest)

    def test_changed_supervision_input_is_not_skipped_or_replaced(self):
        plan = self.open()

        def wrong_fetch(source, index):
            sample = self.fetch(source, index)
            return Fetched(sample.batch, sample.key, sample.chunk, sample.trace, sample.token_count + 1)

        loader = self.loader(plan, fetch=wrong_fetch)
        with self.assertRaisesRegex(ValueError, 'length differs'):
            next(loader)
        self.assertEqual(loader.iteration, 0)
        self.assertEqual(loader.pending, ())

    def test_impossible_visual_layout_fails_without_publishing(self):
        path = Path(self.tmp.name) / 'text-only'
        with self.assertRaisesRegex(ValueError, 'visual pack'):
            write_bfd_plan(path, lengths=self.lengths, ratios=[4, 1],
                           image_flags=[[False] * 16, [False] * 4], **self.layout)
        self.assertFalse(path.exists())

    def test_audited_exclusions_preserve_source_coordinates_and_mix(self):
        path = Path(self.tmp.name) / 'reviewed'
        lengths = [self.lengths[0], [3, 0, 3, 3, 3]]
        images = [self.images[0], [False] * 5]
        with self.assertRaisesRegex(ValueError, 'positive measured dialogue lengths'):
            write_bfd_plan(path, lengths=lengths, ratios=[4, 1], image_flags=images, **self.layout)
        digest = write_bfd_plan(path, lengths=lengths, ratios=[4, 1], image_flags=images,
                                excluded_rows=[[], [1]], **self.layout)
        plan = open_bfd_plan(path, expected_sha256=digest, **self.layout)
        self.assertEqual(plan.meta['source_lengths'], [16, 5])
        self.assertEqual(plan.meta['counts_per_epoch'], [16, 4])
        self.assertEqual(sorted(plan.docs[plan.docs[:, 0] == 1, 1]), [0, 2, 3, 4])
