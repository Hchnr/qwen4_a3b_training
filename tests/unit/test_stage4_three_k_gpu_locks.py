import fcntl
import os
from pathlib import Path
import tempfile
import unittest

from tools.experimental.diagnostic_supervision.three_k_gpu_locks import hold


class ThreeKGpuLocksTest(unittest.TestCase):
    def test_conflict_rejected_then_released(self):
        with tempfile.TemporaryDirectory(prefix='three-k-lock-test-', dir='/tmp') as tmp:
            with hold(Path(tmp)):
                with self.assertRaises(BlockingIOError):
                    with hold(Path(tmp)): pass
            with hold(Path(tmp)): pass

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory(prefix='three-k-lock-test-', dir='/tmp') as tmp:
            (Path(tmp) / 'qwen-selective-gpu0.lock').symlink_to('/dev/null')
            with self.assertRaises(OSError):
                with hold(Path(tmp)): pass


if __name__ == '__main__': unittest.main()
