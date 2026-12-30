import contextlib
import io
import json
import unittest
from unittest.mock import patch

from tools.flash_next_stage4_safe_diagnostics import emit
from tools.flash_next_stage4_three_k_entry import _phase


class SafeDiagnosticsTest(unittest.TestCase):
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
