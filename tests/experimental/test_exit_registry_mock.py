"""Simulated /proc tree; no GPU or real process signaling."""
import tempfile
import unittest
from pathlib import Path

from qwen_sft.megatron.flash_next.exit_rank_registry import RankRegistry


RUN_ID = '0123456789abcdef0123456789abcdef'
ROOT = (100, 200)


class FakeProc:
    def __init__(self, output):
        self.root = ROOT
        self.entries = {ROOT: None, **{(1000 + i, 2000 + i): None for i in range(8)}}
        self.output = str(output).encode()
        self.errors = []
        self.missing_rank = None
        self.changed_stat = None
        self.wrong_session = None
        self.duplicate_rank = None

    def tree(self, _): return self.root, dict(self.entries), self.errors

    def stat(self, pid):
        if pid == self.changed_stat: return {'state': 'R', 'start_ticks': 999999}
        return {'state': 'R', 'start_ticks': 2000 + pid - 1000}

    def cmd(self, pid):
        if pid == self.missing_rank: return [b'python', b'unrelated']
        return [b'python', b'-m', b'qwen_sft.train', b'--out', self.output, b'--diagnostic-exit-grace']

    def env(self, pid):
        rank = pid - 1000 if pid != self.duplicate_rank else 0
        return {b'RANK': str(rank).encode(), b'LOCAL_RANK': str(rank).encode(),
                b'LOCAL_WORLD_SIZE': b'8', b'WORLD_SIZE': b'16',
                b'QWEN_DIAGNOSTIC_EXIT_RUN_ID': (b'f' * 32 if pid == self.wrong_session else RUN_ID.encode())}


class RegistryTest(unittest.TestCase):
    def create(self, root):
        fake = FakeProc(root)
        registry = RankRegistry(root_identity=ROOT, node=0, output=root, run_id=RUN_ID, host='node-a')
        def observe():
            return registry.observe(process_tree=fake.tree, proc_stat=fake.stat,
                                    cmdline=fake.cmd, selected_env=fake.env)
        return fake, registry, observe

    def test_matching_descendants_and_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            _, registry, observe = self.create(Path(temp))
            self.assertTrue(observe())
            self.assertEqual(registry.snapshot()[0], (1000, 2000, 0, 'node-a', ROOT))
            self.assertEqual(len(registry.snapshot()), 8)

    def test_partial_wrong_session_changed_pid_and_tree_error(self):
        for field, value in (('missing_rank', 1001), ('changed_stat', 1001),
                             ('wrong_session', 1001), ('errors', ['proc unavailable']),
                             ('root', (100, 201))):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                fake, registry, observe = self.create(Path(temp))
                setattr(fake, field, value)
                self.assertFalse(observe())
                with self.assertRaises(RuntimeError): registry.snapshot()

    def test_conflicting_rank_permanently_poisoned(self):
        with tempfile.TemporaryDirectory() as temp:
            fake, registry, observe = self.create(Path(temp))
            fake.duplicate_rank = 1001
            self.assertFalse(observe())
            fake.duplicate_rank = None
            self.assertFalse(observe())
            with self.assertRaises(RuntimeError): registry.snapshot()

    def test_registration_after_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, registry, observe = self.create(root)
            (root / 'exit_phase_world16.json').write_text('{}')
            self.assertFalse(observe())
            with self.assertRaises(RuntimeError): registry.snapshot()


if __name__ == '__main__': unittest.main(verbosity=2)
