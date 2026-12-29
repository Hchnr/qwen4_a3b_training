#!/usr/bin/env python3
"""Bounded identity-checked observer tree cleanup after training has ended.

The launcher is the direct parent of both observer roots. Freeze each root and
its descendants before enumerating to prevent a new query from escaping. A D
state is treated as frozen for enumeration, never as cleaned. A process that
cannot be identified or reaped is INCOMPLETE, not a successful launcher exit.
This does not run during training and cannot force an uninterruptible kernel
task to exit.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def info(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text()
        fields = text[text.rfind(')') + 2:].split()
        return {'state': fields[0], 'ppid': int(fields[1]), 'start': int(fields[19])}
    except FileNotFoundError:
        return None


def child_pids(pid):
    result = set()
    for task in Path(f'/proc/{pid}/task').iterdir():
        try:
            result.update(int(x) for x in (task/'children').read_text().split())
        except FileNotFoundError:
            continue
    return result


def capture(pid, start, parent):
    before = info(pid)
    if not before or before['start'] != start or before['ppid'] != parent or before['state'] in ('Z', 'X', 'x'):
        raise ValueError('observer PID, starttime, parent or state differs')
    fd = os.pidfd_open(pid)
    after = info(pid)
    if not after or after['start'] != start or after['ppid'] != parent:
        os.close(fd)
        raise ValueError('observer identity changed while opening pidfd')
    return {'pid': pid, 'start': start, 'ppid': parent, 'fd': fd}


def send(record, sig):
    try:
        signal.pidfd_send_signal(record['fd'], sig)
    except ProcessLookupError:
        pass


def freeze(record, timeout):
    send(record, signal.SIGSTOP)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = info(record['pid'])
        if state is None or state['start'] != record['start']:
            raise ValueError('process disappeared or changed during freeze')
        if state['state'] in ('T', 't', 'D'):
            return
        if state['state'] in ('Z', 'X', 'x'):
            raise ValueError('observer exited during freeze')
        time.sleep(.02)
    raise TimeoutError('could not freeze observer process')


def cleanup(roots, *, owner_pid, freeze_seconds=2., drain_seconds=5.):
    records, errors = [], []
    try:
        for name, pid, start in roots:
            entry = capture(pid, start, owner_pid); entry['name'] = name; entry['root'] = True
            records.append(entry)
            freeze(entry, freeze_seconds)
        index = 0
        while index < len(records):
            parent = records[index]; index += 1
            for pid in sorted(child_pids(parent['pid'])):
                child = info(pid)
                if child is None:
                    continue  # Already reaped before capture.
                if any(item['pid'] == pid for item in records):
                    raise ValueError('duplicate process in observer tree')
                entry = capture(pid, child['start'], parent['pid'])
                entry['name'], entry['root'] = parent['name'] + '-child', False
                records.append(entry)
                freeze(entry, freeze_seconds)
        # Send only through the opened pidfds. Continue stopped tasks so TERM
        # can be delivered; D tasks remain pending until the kernel returns.
        for entry in reversed(records): send(entry, signal.SIGTERM)
        for entry in reversed(records): send(entry, signal.SIGCONT)
        deadline = time.monotonic() + drain_seconds
        unresolved = []
        while True:
            unresolved = []
            for entry in records:
                current = info(entry['pid'])
                if current is None or current['start'] != entry['start']:
                    continue
                if entry['root'] and current['state'] in ('Z', 'X', 'x'):
                    continue  # Its direct parent must still wait/reap it.
                unresolved.append({'name': entry['name'], 'pid': entry['pid'],
                                   'starttime': entry['start'], 'state': current['state']})
            if not unresolved or time.monotonic() >= deadline:
                break
            time.sleep(.05)
        if unresolved: errors.append('observer descendants remain or cannot be reaped')
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
        unresolved = []
        # Never leave a successfully frozen process stopped on an error path.
        for entry in reversed(records):
            try: send(entry, signal.SIGCONT)
            except OSError: pass
    finally:
        for entry in records: os.close(entry['fd'])
    return {'status': 'CLEAN' if not errors else 'INCOMPLETE', 'errors': errors,
            'captured': [{'name': r['name'], 'pid': r['pid'], 'starttime': r['start']} for r in records],
            'unresolved': unresolved}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--owner-pid', type=int, required=True)
    p.add_argument('--root', action='append', required=True, help='name:pid:starttime')
    p.add_argument('--result', type=Path, required=True)
    args = p.parse_args()
    roots = []
    for value in args.root:
        name, pid, start = value.split(':')
        roots.append((name, int(pid), int(start)))
    if (len(roots) != 2 or {x[0] for x in roots} != {'gpu', 'progress'}
            or args.owner_pid <= 1 or len({x[1] for x in roots}) != 2
            or any(pid <= 1 or start <= 0 or pid in (args.owner_pid, os.getpid()) for _, pid, start in roots)
            or args.result.exists() or not args.result.is_absolute() or not args.result.is_relative_to('/tmp')):
        p.error('exactly two distinct observer roots and new local result are required')
    result = cleanup(roots, owner_pid=args.owner_pid)
    fd = os.open(args.result, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as out:
        json.dump(result, out, sort_keys=True); out.write('\n'); out.flush(); os.fsync(out.fileno())
    return 0 if result['status'] == 'CLEAN' else 1


if __name__ == '__main__': raise SystemExit(main())
