"""Terminal validation must not treat race-corrupted runs as successful."""
import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    'flash_next_terminal_evidence',
    Path(__file__).resolve().parents[2] / 'tools' / 'flash_next_terminal_evidence.py',
)
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def healthy_node(tmp_path):
    activity = tmp_path / 'activity'
    activity.mkdir()
    (activity / 'supervisor.jsonl').write_text(
        json.dumps({'status': 'healthy'}) + '\n' + json.dumps({'status': 'torchrun-exited'}) + '\n')
    (activity / 'gpu-observer.exit').write_text('0\n')
    (activity / 'gpu-observer.stop').write_text('requested\n')
    (activity / 'memory-observer.exit').write_text('0\n')
    (activity / 'memory-observer.stop').write_text('requested\n')
    (activity / 'progress-observer.exit').write_text('0\n')
    (activity / 'progress.jsonl').write_text('{"status":"OBSERVING"}\n{"status":"TARGET_EXITED"}\n')
    sub = {'exit_code': 0, 'tree_empty_echild': True, 'adopted_children_signalled': 0,
           'timed_out': False, 'interrupted': False}
    return activity, sub


def test_clean_terminal_record(tmp_path):
    activity, sub = healthy_node(tmp_path)
    assert evidence.node_issues(activity, 0, 0, 0, sub) == []


@pytest.mark.parametrize('field,value', [('adopted_reaped_exit_nonzero', 1),
                                         ('adopted_reaped_signalled', 1),
                                         ('adopted_reaped_exit_zero', None)])
def test_v2_wait_status_requires_complete_normal_children(tmp_path, field, value):
    activity, sub = healthy_node(tmp_path)
    sub.update(cleanup_schema=2, adopted_reaped_exit_zero=1,
               adopted_reaped_exit_nonzero=0, adopted_reaped_signalled=0)
    assert evidence.node_issues(activity, 0, 0, 0, sub) == []
    sub[field] = value
    assert evidence.node_issues(activity, 0, 0, 0, sub)


@pytest.mark.parametrize('case', ['supervisor_nonzero', 'launcher_nonzero', 'child_nonzero', 'abort',
                                  'watchdog_failure', 'supervisor_failure_event', 'missing_terminal',
                                  'malformed_log', 'missing_echild', 'rescued_child', 'timeout', 'interrupted',
                                  'missing_subreaper', 'grace_success_false_claim', 'gpu_exit_nonzero',
                                  'gpu_stop_missing', 'gpu_early_exit', 'memory_exit_nonzero',
                                  'memory_early_exit', 'progress_exit_nonzero', 'progress_unavailable'])
def test_any_incomplete_or_failing_terminal_evidence_is_rejected(tmp_path, case):
    activity, sub = healthy_node(tmp_path)
    launcher = supervisor = child = 0
    if case == 'supervisor_nonzero': supervisor = 1
    if case == 'launcher_nonzero': launcher = 143
    if case == 'child_nonzero': child = 143
    if case == 'abort': (activity / 'memory.abort.json').write_text('{}')
    if case == 'watchdog_failure': (activity / 'launcher-events.log').write_text('progress stale\n')
    if case == 'supervisor_failure_event':
        (activity / 'supervisor.jsonl').write_text(json.dumps({'reason': 'gpu samples stale'}) + '\n')
    if case == 'missing_terminal': (activity / 'supervisor.jsonl').write_text('{"status":"healthy"}\n')
    if case == 'malformed_log': (activity / 'supervisor.jsonl').write_text('not json\n')
    if case == 'missing_echild': sub['tree_empty_echild'] = False
    if case == 'rescued_child': sub['adopted_children_signalled'] = 1
    if case == 'timeout': sub['timed_out'] = True
    if case == 'interrupted': sub['interrupted'] = True
    if case == 'missing_subreaper': sub = None
    if case == 'gpu_exit_nonzero': (activity / 'gpu-observer.exit').write_text('1\n')
    if case == 'gpu_stop_missing': (activity / 'gpu-observer.stop').unlink()
    if case == 'gpu_early_exit': (activity / 'gpu-observer.stop').write_text('already-exited\n')
    if case == 'memory_exit_nonzero': (activity / 'memory-observer.exit').write_text('1\n')
    if case == 'memory_early_exit': (activity / 'memory-observer.stop').write_text('already-exited\n')
    if case == 'progress_exit_nonzero': (activity / 'progress-observer.exit').write_text('2\n')
    if case == 'progress_unavailable': (activity / 'progress.jsonl').write_text('{"status":"OBSERVATION_UNAVAILABLE"}\n')
    if case == 'grace_success_false_claim':
        (activity / 'teardown-grace.jsonl').write_text(json.dumps({'status': 'teardown_grace', 'success': True}) + '\n')
    assert evidence.node_issues(activity, launcher, supervisor, child, sub)


def test_gpu_collision_never_accepts_clean_exit(tmp_path):
    activity, sub = healthy_node(tmp_path)
    (activity / 'gpu-collision.json').write_text('{"status":"GPU_PROCESS_COLLISION"}\n')
    assert evidence.node_issues(activity, 0, 0, 0, sub)


def test_two_nodes_require_all_exit_files(tmp_path):
    activity, sub = healthy_node(tmp_path)
    (activity / 'supervisor.exit').write_text('0\n')
    (activity / 'torchrun-wrapper.exit').write_text('0\n')
    launcher = tmp_path / 'launcher.exit'; launcher.write_text('0\n')
    subfile = tmp_path / 'subreaper.json'; subfile.write_text(json.dumps(sub))
    assert evidence.read_node(activity, launcher, subfile) == []
    (activity / 'supervisor.exit').unlink()
    assert evidence.read_node(activity, launcher, subfile)
