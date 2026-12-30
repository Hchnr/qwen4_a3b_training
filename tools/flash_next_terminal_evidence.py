"""Fail-closed checks for a node-local 12-step diagnostic terminal record."""
import argparse
import json
from pathlib import Path


def local_supervisor_issues(activity, supervisor_exit, child_exit):
    activity = Path(activity)
    issues = []
    if supervisor_exit != 0:
        issues.append('supervisor exit is not zero')
    if child_exit != 0:
        issues.append('timeout/torchrun child exit is not zero')
    try:
        gpu_exit = int((activity / 'gpu-observer.exit').read_text().strip())
        gpu_stop = (activity / 'gpu-observer.stop').read_text().strip()
        if gpu_exit != 0 or gpu_stop != 'requested':
            issues.append('GPU observer did not exit zero after a requested stop')
    except (OSError, ValueError):
        issues.append('GPU observer stop or exit evidence missing or malformed')
    try:
        memory_exit = int((activity / 'memory-observer.exit').read_text().strip())
        memory_stop = (activity / 'memory-observer.stop').read_text().strip()
        if memory_exit != 0 or memory_stop != 'requested':
            issues.append('memory observer did not exit zero after a requested stop')
    except (OSError, ValueError):
        issues.append('memory observer stop or exit evidence missing or malformed')
    try:
        progress_exit = int((activity / 'progress-observer.exit').read_text().strip())
        progress = [json.loads(line) for line in (activity / 'progress.jsonl').read_text().splitlines()]
        if (progress_exit != 0 or not progress or progress[-1].get('status') != 'TARGET_EXITED'
                or any(row.get('status') in ('NO_VISIBLE_PROGRESS', 'TARGET_REUSED', 'TARGET_NOT_STARTED',
                                              'OBSERVATION_UNAVAILABLE') for row in progress)):
            issues.append('progress observer lacks its normal target-exited result')
    except (OSError, ValueError, TypeError):
        issues.append('progress observer exit or event evidence missing or malformed')
    if (activity / 'memory.abort.json').exists():
        issues.append('memory abort file exists')
    if (activity / 'gpu-collision.json').exists():
        issues.append('GPU process collision evidence exists')
    events = activity / 'launcher-events.log'
    if events.exists() and events.read_bytes().strip():
        issues.append('launcher recorded a watchdog violation')
    try:
        rows = [json.loads(line) for line in (activity / 'supervisor.jsonl').read_text().splitlines()]
        if not rows or rows[-1].get('status') != 'torchrun-exited':
            issues.append('supervisor lacks its normal terminal event')
        if any(row.get('reason') is not None or row.get('targets') is not None
               or row.get('status') not in ('healthy', 'torchrun-exited') for row in rows):
            issues.append('supervisor contains a failure or unexpected event')
        if sum(row.get('status') == 'torchrun-exited' for row in rows) != 1:
            issues.append('supervisor normal terminal event is missing or duplicated')
    except (OSError, ValueError, TypeError):
        issues.append('supervisor evidence missing or malformed')
    grace_path = activity / 'teardown-grace.jsonl'
    if grace_path.exists():
        try:
            grace = [json.loads(line) for line in grace_path.read_text().splitlines()]
            for row in grace:
                if (row.get('status') != 'teardown_grace' or row.get('success') is not False
                        or row.get('reason') != 'gpu samples stale'
                        or not (type(row.get('finished_monotonic_ns')) is int
                                and type(row.get('monotonic_ns')) is int
                                and type(row.get('deadline_monotonic_ns')) is int
                                and row['finished_monotonic_ns'] <= row['monotonic_ns']
                                < row['deadline_monotonic_ns']
                                <= row['finished_monotonic_ns'] + 120 * 10**9)):
                    raise ValueError('invalid teardown grace event')
        except (OSError, ValueError, TypeError):
            issues.append('teardown grace evidence malformed')
    return issues


def node_issues(activity, launcher_exit, supervisor_exit, child_exit, subreaper):
    issues = local_supervisor_issues(activity, supervisor_exit, child_exit)
    if launcher_exit != 0:
        issues.append('launcher exit is not zero')
    if (not isinstance(subreaper, dict) or subreaper.get('exit_code') != 0
            or subreaper.get('tree_empty_echild') is not True
            or subreaper.get('adopted_children_signalled') != 0
            or subreaper.get('timed_out') is not False or subreaper.get('interrupted') is not False):
        issues.append('subreaper exit or cleanup evidence does not prove clean completion')
    if isinstance(subreaper, dict) and 'cleanup_schema' in subreaper:
        counts = [subreaper.get(key) for key in ('adopted_reaped_exit_zero',
                  'adopted_reaped_exit_nonzero', 'adopted_reaped_signalled')]
        if (subreaper['cleanup_schema'] != 2 or any(type(v) is not int or v < 0 for v in counts)
                or counts[1:] != [0, 0]):
            issues.append('subreaper detailed wait-status evidence is incomplete or abnormal')
    return issues


def read_node(activity, launcher_exit_file, subreaper_file):
    activity = Path(activity)
    try:
        launcher_exit = int(Path(launcher_exit_file).read_text().strip())
        supervisor_exit = int((activity / 'supervisor.exit').read_text().strip())
        child_exit = int((activity / 'torchrun-wrapper.exit').read_text().strip())
        subreaper = json.loads(Path(subreaper_file).read_text())
    except (OSError, ValueError, TypeError):
        return ['missing or malformed exit/cleanup evidence']
    return node_issues(activity, launcher_exit, supervisor_exit, child_exit, subreaper)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--activity', type=Path)
    p.add_argument('--supervisor-exit', type=int)
    p.add_argument('--child-exit', type=int)
    for node in (0, 1):
        p.add_argument(f'--node{node}-activity', type=Path)
        p.add_argument(f'--node{node}-launcher-exit', type=Path)
        p.add_argument(f'--node{node}-subreaper', type=Path)
    args = p.parse_args()
    local = (args.activity, args.supervisor_exit, args.child_exit)
    paired = [(getattr(args, f'node{n}_activity'), getattr(args, f'node{n}_launcher_exit'),
               getattr(args, f'node{n}_subreaper')) for n in (0, 1)]
    if all(value is not None for value in local) and all(value is None for row in paired for value in row):
        issues = local_supervisor_issues(*local)
        status = 'LOCAL_SUPERVISOR_CLEAN'
    elif all(value is None for value in local) and all(value is not None for row in paired for value in row):
        issues = [f'node{node}: {issue}' for node, row in enumerate(paired) for issue in read_node(*row)]
        status = 'TERMINAL_EVIDENCE_CLEAN'
    else:
        p.error('provide either all three local arguments or all six paired-node arguments')
    print(json.dumps({'status': 'INCOMPLETE' if issues else status, 'issues': issues,
                      'scope': 'terminal process and monitoring evidence only; not model correctness or MFU'}))
    return int(bool(issues))


if __name__ == '__main__':
    raise SystemExit(main())
