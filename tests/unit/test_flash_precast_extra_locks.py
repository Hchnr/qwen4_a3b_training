"""CPU-only conflict/rollback tests for the optional outer GPU locks."""
import fcntl
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / 'tests/experimental/launcher_signal_contract/precast_extra_locks.py'
spec = importlib.util.spec_from_file_location('precast_extra_locks_test', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExtraLockTests(unittest.TestCase):
    def test_scope_and_success(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            root=Path(d)
            with self.assertRaises(ValueError): module.paths(root, (0, 1))
            held=module.acquire(root, (2, 3))
            try:
                self.assertEqual(len(held), 10)
                for fd in held: os.set_inheritable(fd, True)
                module.verify(root, (2, 3), held)
                with self.assertRaises(BlockingIOError): module.acquire(root, (2, 3))
            finally:
                for fd in held: os.close(fd)
            other=module.acquire(root, (2, 3))
            for fd in other: os.close(fd)

    def test_partial_failure_releases_previously_taken_locks(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            root=Path(d); paths=module.paths(root, (2, 3))
            blocked=os.open(paths[-1], os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(blocked, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with self.assertRaises(BlockingIOError): module.acquire(root, (2, 3))
                fd=os.open(paths[0], os.O_RDWR)
                try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally: os.close(fd)
            finally:
                os.close(blocked)


if __name__ == '__main__': unittest.main()
