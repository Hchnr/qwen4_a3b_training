"""Exercise the diagnostic's real Linux subreaper with owned subprocesses."""
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def node_tmp():
    with tempfile.TemporaryDirectory(prefix='flash-subreap-test-', dir='/tmp') as directory:
        yield Path(directory)


@pytest.mark.parametrize('scenario,expected', [('clean', 0), ('orphan-session', 1), ('timeout', 124)])
def test_subreaper_reports_real_completion_and_orphan_cleanup(node_tmp, scenario, expected):
    run = node_tmp / 'run'; run.mkdir()
    script = run / 'train_node.sh'
    if scenario == 'clean':
        body = '(sleep .05) & wait\nexit 0\n'
    elif scenario == 'timeout':
        body = 'sleep 10\n'
    else:
        ready = node_tmp / 'ready'
        python_code = f'import os,time; os.setsid(); open({str(ready)!r},"w").close(); time.sleep(10)'
        body = (f'{shlex.quote(sys.executable)} -c {shlex.quote(python_code)} &\n'
                f'for i in $(seq 1 50); do [ -f {shlex.quote(str(ready))} ] && break; sleep .02; done\n'
                f'[ -f {shlex.quote(str(ready))} ] || exit 2\nexit 0\n')
    script.write_text('#!/usr/bin/env bash\n' + body)
    result_file, output_file = node_tmp / 'result.json', node_tmp / 'output.log'
    command = [sys.executable, str(ROOT / 'tools/flash_next_subreap_diagnostic.py'),
               '--output', str(output_file), '--result', str(result_file), '--timeout-seconds', '1', '--',
               '/bin/bash', str(script), str(run), '0', 'diagnostic', '29412', '/tmp/checkpoint', '/tmp/proof',
               'configs/run/example.toml', 'private-test-token', '12']
    result = subprocess.run(command, text=True, capture_output=True, timeout=8)
    assert result.returncode == expected, (result.stdout, result.stderr)
    record = json.loads(result_file.read_text())
    assert record['exit_code'] == expected and record['tree_empty_echild'] is True
    if scenario == 'clean':
        assert record['adopted_children_signalled'] == 0 and record['timed_out'] is False
    elif scenario == 'orphan-session':
        assert record['adopted_children_signalled'] > 0
    else:
        assert record['timed_out'] is True
