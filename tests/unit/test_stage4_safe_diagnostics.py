import contextlib
import io
import json
import unittest
import os
from pathlib import Path
import stat
import tempfile
from unittest.mock import patch

from tools.flash_next_stage4_safe_diagnostics import emit, write_private_traceback
from tools.flash_next_stage4_three_k_entry import _phase


class SafeDiagnosticsTest(unittest.TestCase):
    def test_private_full_traceback_and_no_public_exception_text(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as root:
            stream = io.StringIO()
            try:
                try: raise ValueError('SECRET_INNER')
                except ValueError: raise RuntimeError('SECRET_OUTER') from None
            except RuntimeError as exc:
                with patch.dict('os.environ', {'RANK':'15','QWEN_THREE_K_PRIVATE_RUN':root}, clear=True), contextlib.redirect_stderr(stream):
                    emit('rank', exc)
            self.assertNotIn('SECRET', stream.getvalue())
            private_dir = Path(root) / 'private-tracebacks'
            self.assertEqual(stat.S_IMODE(private_dir.stat().st_mode), 0o700)
            files = list(private_dir.iterdir())
            self.assertEqual(len(files), 1)
            self.assertEqual(stat.S_IMODE(files[0].stat().st_mode), 0o600)
            content = files[0].read_text()
            self.assertIn('SECRET_INNER', content)
            self.assertIn('SECRET_OUTER', content)
            self.assertIn('test_private_full_traceback', content)

    def test_private_traceback_rejects_unsafe_directory_and_symlink(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as root:
            with patch.dict('os.environ', {'RANK':'0','QWEN_THREE_K_PRIVATE_RUN':root}, clear=True):
                os.chmod(root, 0o755)
                with self.assertRaises(PermissionError): write_private_traceback(ValueError('secret'))
                os.chmod(root, 0o700)
                os.symlink('/tmp', Path(root) / 'private-tracebacks')
                with self.assertRaises(OSError): write_private_traceback(ValueError('secret'))

    def test_nested_private_exception_has_only_allowlisted_metadata(self):
        stream=io.StringIO()
        try:
            try:raise ValueError('PRIVATE_SAMPLE_OR_PATH')
            except ValueError:raise RuntimeError('PRIVATE_CONTEXT') from None
        except RuntimeError as exc:
            with patch.dict('os.environ',{'RANK':'15'},clear=True),contextlib.redirect_stderr(stream):
                emit('rank',exc)
        self.assertNotIn('PRIVATE',stream.getvalue())
        data=json.loads(stream.getvalue())
        self.assertEqual(data['rank'],15)
        self.assertEqual([x['category'] for x in data['chain']],['RuntimeError','ValueError'])

    def test_world_failure_reports_stage_but_not_exception_text(self):
        stream=io.StringIO()
        def fail():raise ValueError('SECRET_INPUT')
        with patch('tools.flash_next_stage4_three_k_entry._world_vote',return_value=False),contextlib.redirect_stderr(stream):
            with self.assertRaises(RuntimeError):_phase(fail,'entry_identity')
        self.assertNotIn('SECRET_INPUT',stream.getvalue())
        self.assertEqual([json.loads(line)['status'] for line in stream.getvalue().splitlines()],['ENTER','ERROR'])


if __name__=='__main__':unittest.main()
