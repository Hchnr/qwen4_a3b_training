"""Opt-in bounded teardown grace around the existing local supervisor.

Only GPU *stale samples* may be deferred, after every local rank has completed
the requested no-save GA1/GA4 entrypoint and trace checks. Memory, progress, abort,
GPU observer death, process identity, heartbeat and real exit status remain
governed by the original supervisor. A grace event is not a successful run.
"""
import argparse
import json
from pathlib import Path
import sys
import time

from flash_next_teardown_guard import TeardownGrace, local_ranks_finished


def install_grace(supervisor_type, *, completion, traces, node, final_step, seconds, on_defer, ga=1):
    original = supervisor_type.check
    grace = TeardownGrace(seconds)
    def check(self, now):
        # Original check returns on its first issue. Check all non-GPU observers
        # first so an earlier GPU-stale finding cannot hide a memory/progress
        # failure while teardown grace is being considered.
        names = [watch.identity.name for watch in self.watches]
        if sorted(names) != ['gpu', 'memory', 'progress']:
            raise RuntimeError('unexpected observer set')
        order = {'memory': 0, 'progress': 1, 'gpu': 2}
        self.watches.sort(key=lambda watch: order[watch.identity.name])
        reason = original(self, now)
        if reason != 'gpu samples stale':
            return reason
        completed = local_ranks_finished(completion, traces, node, final_step, now, ga=ga)
        if grace.defer(reason, now, completed):
            on_defer({'status': 'teardown_grace', 'reason': reason,
                      'monotonic_ns': now, 'finished_monotonic_ns': completed,
                      'deadline_monotonic_ns': completed + grace.duration_ns,
                      'success': False})
            return None
        return reason
    supervisor_type.check = check
    def uninstall():
        supervisor_type.check = original
    return uninstall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completion-dir', type=Path, required=True)
    parser.add_argument('--trace-dir', type=Path, required=True)
    parser.add_argument('--node', type=int, choices=(0, 1), required=True)
    parser.add_argument('--final-step', type=int, choices=(12,), required=True)
    parser.add_argument('--ga', type=int, choices=(1, 4), default=1)
    parser.add_argument('--teardown-grace-seconds', type=float, default=120)
    parser.add_argument('--teardown-events', type=Path, required=True)
    args, rest = parser.parse_known_args()
    for p in (args.completion_dir, args.trace_dir, args.teardown_events):
        if not p.is_absolute() or not p.resolve(strict=False).is_relative_to('/tmp'):
            raise ValueError('all teardown evidence must be node-local under /tmp')
    if not args.completion_dir.is_dir() or args.completion_dir.is_symlink():
        raise ValueError('completion marker directory must already exist and not be a symlink')
    if args.teardown_events.exists() or args.teardown_events.is_symlink():
        raise FileExistsError(args.teardown_events)
    import local_supervisor
    def log(event):
        event['wall_time_ns'] = time.time_ns()
        with args.teardown_events.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event, sort_keys=True) + '\n'); stream.flush()
    uninstall = install_grace(local_supervisor.Supervisor, completion=args.completion_dir,
                              traces=args.trace_dir, node=args.node, final_step=args.final_step,
                              seconds=args.teardown_grace_seconds, on_defer=log, ga=args.ga)
    try:
        sys.argv = [sys.argv[0], *rest]
        return local_supervisor.main()
    finally:
        uninstall()


if __name__ == '__main__':
    raise SystemExit(main())
