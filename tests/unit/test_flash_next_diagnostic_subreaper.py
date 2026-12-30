"""Real child-process checks for the independent diagnostic subreaper."""
import json
import os
from pathlib import Path
import subprocess
import sys


TOOLS = Path(__file__).resolve().parents[2] / 'tools'


def run_case(tmp_path, source, timeout=5):
    child = tmp_path / 'child.py'
    child.write_text(source)
    output = tmp_path / 'target.log'
    script = ('import json,os,sys\n'
              f'sys.path.insert(0,{str(TOOLS)!r})\n'
              'from flash_next_diagnostic_subreaper import _run_subreaped\n'
              'from pathlib import Path\n'
              f'code,report=_run_subreaped([{sys.executable!r},{str(child)!r}],os.environ,'
              f'Path({str(output)!r}),{timeout},grace_seconds=.1,drain_seconds=5,natural_drain_seconds=.2)\n'
              'print(json.dumps(dict(code=code,**report)))\n')
    proc = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=12, check=True)
    return json.loads(proc.stdout)


def test_reaps_known_zombie_before_considering_signal(tmp_path):
    report = run_case(tmp_path, '''import os,time
pid=os.fork()
if pid==0: os._exit(0)
for _ in range(1000):
    try:
        if open(f'/proc/{pid}/stat').read().split(') ',1)[1].split()[0]=='Z': break
    except FileNotFoundError: break
    time.sleep(.001)
else: os._exit(3)
os._exit(0)
''')
    assert report['code'] == 0
    assert report['tree_empty_echild'] is True
    assert report['adopted_reaped_exit_zero'] == 1
    assert report['adopted_children_signalled'] == 0


def test_nonzero_orphan_is_not_normal_success(tmp_path):
    report = run_case(tmp_path, '''import os,time
pid=os.fork()
if pid==0: os._exit(23)
for _ in range(1000):
    if open(f'/proc/{pid}/stat').read().split(') ',1)[1].split()[0]=='Z': break
    time.sleep(.001)
else: os._exit(3)
os._exit(0)
''')
    assert report['code'] == 1
    assert report['adopted_reaped_exit_nonzero'] == 1
    assert report['adopted_children_signalled'] == 0
    assert report['tree_empty_echild'] is True


def test_living_detached_orphan_is_killed_and_fails(tmp_path):
    report = run_case(tmp_path, '''import os,time
pid=os.fork()
if pid==0:
    os.setsid()
    time.sleep(30)
    os._exit(0)
time.sleep(.1)
os._exit(0)
''')
    assert report['code'] == 1
    assert report['adopted_children_signalled'] == 1
    assert report['adopted_reaped_signalled'] == 1
    assert report['tree_empty_echild'] is True


def test_orphan_exiting_within_grace_is_reaped_without_signal(tmp_path):
    report = run_case(tmp_path, '''import os,time
pid=os.fork()
if pid==0:
    time.sleep(.1)
    os._exit(0)
os._exit(0)
''')
    assert report['code'] == 0
    assert report['adopted_children_signalled'] == 0
    assert report['adopted_reaped_exit_zero'] == 1
    assert report['tree_empty_echild'] is True


def test_timeout_remains_failure(tmp_path):
    report = run_case(tmp_path, 'import time\ntime.sleep(30)\n', timeout=.1)
    assert report['code'] == 124
    assert report['timed_out'] is True
    assert report['tree_empty_echild'] is True
