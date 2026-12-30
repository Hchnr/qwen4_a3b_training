"""Run one isolated 12- or 60-step diagnostic launcher under a Linux subreaper.

This wrapper accepts no arbitrary training mode. It writes the real launcher
and adopted-child cleanup results separately; an interrupted, timed-out or
unclean process tree cannot report success.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from flash_next_diagnostic_subreaper import _run_subreaped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--timeout-seconds', type=int, default=14400)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if (len(command) != 11 or Path(command[0]).name != 'bash'
            or not Path(command[1]).is_absolute() or not Path(command[1]).is_relative_to('/tmp')
            or command[3] not in ('0', '1') or command[4] != 'diagnostic' or command[-1] not in ('12', '60')):
        parser.error('requires the explicit node-local 12- or 60-step diagnostic launcher command')
    if args.timeout_seconds < 1:
        parser.error('timeout must be positive')
    for path in (args.output, args.result):
        if (not path.is_absolute() or not path.parent.resolve(strict=True).is_relative_to('/tmp')
                or path.exists() or path.is_symlink()):
            parser.error('output and result must be new node-local files under /tmp')
    code, cleanup = _run_subreaped(command, dict(os.environ), args.output, args.timeout_seconds)
    report = {'exit_code': code, **cleanup}
    fd = os.open(args.result, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(report, f, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    print(json.dumps(report, sort_keys=True))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
