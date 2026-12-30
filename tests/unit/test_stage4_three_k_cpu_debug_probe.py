import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.flash_next_stage4_three_k_cpu_debug_probe import main,run


class CpuDebugProbeTest(unittest.TestCase):
    def test_refuses_non_cpu_environment_before_loading(self):
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'},clear=True):
            with self.assertRaisesRegex(ValueError,'CPU-only'):run(1)

    def test_failure_retains_only_redacted_diagnostic(self):
        read_fd,write_fd=os.pipe()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ,{'FRESH_MATCH_RESULT_FD':str(write_fd),'TMPDIR':tmp},clear=True), \
                 patch('tools.flash_next_stage4_three_k_cpu_debug_probe.run',side_effect=ValueError('SECRET_SAMPLE')):
                self.assertEqual(main(),1)
            events=os.read(read_fd,65536).decode();os.close(read_fd)
            result=[json.loads(line) for line in events.splitlines()]
            self.assertEqual(result[-1]['result']['match'],'unknown')
            diagnostic=(Path(tmp)/'safe-error.jsonl').read_text()
            self.assertNotIn('SECRET_SAMPLE',diagnostic)
            self.assertEqual(json.loads(diagnostic)['chain'][0]['category'],'ValueError')


if __name__=='__main__':unittest.main()
