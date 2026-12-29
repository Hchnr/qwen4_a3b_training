import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import flash_next_nsys_rank_exec as rank_exec
import flash_next_nsys_capture as capture


def test_only_selected_rank_is_wrapped_and_shell_text_is_not_interpreted():
    args = ['/venv/bin/python', '-m', 'qwen_sft.train', '--label', 'literal $(not-executed)']
    base = dict(world=16, target=15, nsys='/usr/local/cuda/bin/nsys', session='flash_test_123')
    assert rank_exec.build_command(args, rank=0, **base) == args
    chosen = rank_exec.build_command(args, rank=15, **base)
    assert chosen == ['/usr/local/cuda/bin/nsys', 'launch', '--session-new=flash_test_123',
                      '--trace=cuda,nvtx,nccl', '--wait=primary', *args]
    for changes in (dict(rank=16), dict(target=16), dict(session='bad;session'), dict(nsys='nsys')):
        with pytest.raises(ValueError):
            rank_exec.build_command(args, **(base | {'rank': 0} | changes))


def test_latest_step_ignores_incomplete_log_line(tmp_path):
    p = tmp_path / 'train.log'
    p.write_text('iteration 10/60 | done\niteration 11/60 | incomplete')
    assert capture.latest_iteration(p) == 10
    p.write_text(p.read_text() + '\n')
    assert capture.latest_iteration(p) == 11


def test_marker_rejects_reused_pid_and_symbolic_link(tmp_path, monkeypatch):
    p = tmp_path / 'marker.json'
    p.write_text(json.dumps({'schema': 1, 'session': 'flash_test_123', 'target_rank': 15,
                             'pid': 123, 'start_ticks': 10}))
    monkeypatch.setattr(capture, 'proc_start', lambda pid: 11)
    with pytest.raises(RuntimeError, match='reused'):
        capture.verify_marker(p, session='flash_test_123', target=15, nsys='/x/nsys')
    link = tmp_path / 'link'; link.symlink_to(p)
    with pytest.raises(ValueError, match='symbolic'):
        capture.verify_marker(link, session='flash_test_123', target=15, nsys='/x/nsys')


def options(tmp):
    return SimpleNamespace(session='flash_test_123', target_rank=15, after_step=10, through_step=12,
        poll=.5, wait_timeout=1, capture_timeout=1, cli_timeout=1, marker=tmp/'marker',
        log=tmp/'log', output=tmp/'capture.prof', record=tmp/'capture.jsonl', nsys='/x/nsys')


def test_capture_uses_no_cpu_perf_and_never_signals_training(tmp_path, monkeypatch):
    a = options(tmp_path); a.log.write_text('iteration 10/60\n')
    monkeypatch.setattr(capture, 'verify_marker', lambda *args, **kwargs: {'pid': 123, 'start_ticks': 99})
    steps = iter([10, 12]); monkeypatch.setattr(capture, 'wait_for_step', lambda *args, **kwargs: next(steps))
    calls = []
    def cli(command, *, timeout):
        calls.append(command)
        if command[1] == 'stop': Path(str(a.output) + '.nsys-rep').write_bytes(b'profile')
        return {'rc': 0, 'elapsed_ns': 3, 'stdout': '', 'stderr': ''}
    monkeypatch.setattr(capture, 'run_cli', cli)
    assert capture.capture(a) == 0
    assert calls[0][1] == 'start' and '--sample=none' in calls[0] and '--cpuctxsw=none' in calls[0]
    assert not any(x.startswith('--trace=') for x in calls[0])
    assert calls[1] == ['/x/nsys', 'stop', '--session=flash_test_123']
    assert [json.loads(line)['event'] for line in a.record.read_text().splitlines()][-1] == 'capture_finished'
    with pytest.raises(FileExistsError): capture.capture(a)


def test_start_timeout_stops_only_unique_session_and_is_incomplete(tmp_path, monkeypatch):
    a = options(tmp_path); a.log.write_text('iteration 10/60\n')
    monkeypatch.setattr(capture, 'verify_marker', lambda *args, **kwargs: {'pid': 123, 'start_ticks': 99})
    monkeypatch.setattr(capture, 'wait_for_step', lambda *args, **kwargs: 10)
    calls = []
    def cli(command, *, timeout):
        calls.append(command)
        return {'rc': None if command[1] == 'start' else 0, 'elapsed_ns': 4}
    monkeypatch.setattr(capture, 'run_cli', cli)
    assert capture.capture(a) == 1
    assert calls[-1] == ['/x/nsys', 'stop', '--session=flash_test_123']
    assert json.loads(a.record.read_text().splitlines()[-1])['status'] == 'INCOMPLETE'
