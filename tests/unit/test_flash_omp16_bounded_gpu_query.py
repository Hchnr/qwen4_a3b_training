"""GPU polling timeouts must not block the independent memory supervisor."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/flash_omp16_tiny_guard'))
spec = importlib.util.spec_from_file_location('omp16_dual_guard', ROOT/'tools/flash_omp16_tiny_guard/dual_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class BoundedQueryTest(unittest.TestCase):
    def test_success_and_nonzero_exit(self):
        self.assertEqual(guard.bounded_query([sys.executable, '-c', 'print("ok")'], timeout=2), 'ok\n')
        with self.assertRaises(RuntimeError):
            guard.bounded_query([sys.executable, '-c', 'raise SystemExit(7)'], timeout=2)

    def test_timeout_returns_without_blocking_and_kills_child(self):
        # This is a sleeping, killable process, not a real kernel D-state.
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            pid_path = Path(directory)/'pid'
            code = ('import os,signal,time; '
                    f'open({str(pid_path)!r},"w").write(str(os.getpid())); '
                    'signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)')
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                guard.bounded_query([sys.executable, '-c', code], timeout=0.5)
            self.assertLess(time.monotonic()-start, 2.0)
            pid = int(pid_path.read_text())
            deadline = time.monotonic()+3
            while time.monotonic()<deadline:
                try:
                    waited, status = os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    waited = pid
                if waited:
                    break
                time.sleep(.01)
            else:
                self.fail('killable test child was not reaped')


if __name__ == '__main__':
    unittest.main()
