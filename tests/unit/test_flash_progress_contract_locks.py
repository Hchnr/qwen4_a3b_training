"""Full-node locks must cover both production and experimental namespaces."""
import fcntl
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]/'tests/experimental/launcher_signal_contract'
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('progress_contract_locks',ROOT/'progress_contract_locks.py')
locks=importlib.util.module_from_spec(spec);spec.loader.exec_module(locks)


class FullLocks(unittest.TestCase):
    def test_hold_all_namespaces_and_release(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);paths=locks.paths(root,range(8))
            self.assertEqual(len(paths),57);self.assertEqual(len(set(paths)),57)
            held=locks.acquire(root,range(8))
            try:
                for fd in held:os.set_inheritable(fd,True)
                locks.verify(root,range(8),held)
                for path in paths:
                    other=os.open(path,os.O_RDWR)
                    try:
                        with self.assertRaises(BlockingIOError):fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    finally:os.close(other)
            finally:
                for fd in held:os.close(fd)
            for path in paths:
                fd=os.open(path,os.O_RDWR)
                try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                finally:os.close(fd)


if __name__=='__main__':unittest.main()
