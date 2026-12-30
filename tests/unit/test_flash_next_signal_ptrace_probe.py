"""The prototype traces only its own CPU child; it is not a training tracer."""
import json
import shutil
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / 'tools/flash_next_signal_ptrace_probe.c'


class SignalPtraceProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which('cc')
        if cc is None:
            raise unittest.SkipTest('C compiler unavailable')
        cls.tmp = tempfile.TemporaryDirectory(prefix='flash-signal-test-')
        cls.exe = Path(cls.tmp.name) / 'probe'
        subprocess.run([cc, '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2', str(SOURCE), '-o', str(cls.exe)],
                       check=True, timeout=30)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_probe(self, *args):
        result = subprocess.run([str(self.exe), *args], capture_output=True, text=True, timeout=10)
        if result.returncode == 77:
            self.skipTest('PTRACE_TRACEME unavailable; production tracing must remain disabled')
        return result

    def test_records_sender_and_preserves_delivery(self):
        for args, signo in (([], signal.SIGTERM), (['--sigint'], signal.SIGINT),
                            (['--parent-sender'], signal.SIGTERM)):
            with self.subTest(args=args):
                result = self.run_probe(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                record = json.loads(result.stdout)
                self.assertEqual(record['status'], 'PASS')
                self.assertEqual(record['signo'], signo)
                self.assertEqual(record['sender_pid'], record['expected_pid'])
                self.assertTrue(record['matched'] and record['forwarded'])

    def test_wrong_sender_fails_closed_but_forwards_signal(self):
        result = self.run_probe('--inject-bad-expectation')
        self.assertEqual(result.returncode, 1)
        record = json.loads(result.stdout)
        self.assertEqual(record['status'], 'FAIL')
        self.assertFalse(record['matched'])
        self.assertTrue(record['forwarded'])

    def test_invalid_argument_is_rejected(self):
        result = self.run_probe('--not-a-valid-option')
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)


if __name__ == '__main__':
    unittest.main()
