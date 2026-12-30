#!/usr/bin/env python3
"""Node-local GPU telemetry with unknown distinct from process health."""
import argparse
import json
from pathlib import Path
import signal
import time

from progress_watch import AsyncGpuSampler


def valid(gpus):
    return (isinstance(gpus, list) and len(gpus) == 8
            and all(isinstance(x, dict) and type(x.get('index')) is int
                    and type(x.get('memory_used_mib')) is int
                    and type(x.get('memory_total_mib')) is int
                    and type(x.get('utilization_percent')) is int
                    and isinstance(x.get('uuid'), str) and bool(x['uuid'])
                    and x['memory_total_mib'] > 0
                    and 0 <= x['memory_used_mib'] <= x['memory_total_mib']
                    and 0 <= x['utilization_percent'] <= 100 for x in gpus)
            and {x['index'] for x in gpus} == set(range(8)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stop-file', type=Path, required=True)
    p.add_argument('--interval-seconds', type=float, default=1.)
    args = p.parse_args()
    if args.interval_seconds <= 0 or args.stop_file.exists():
        p.error('invalid interval or existing stop file')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sampler = AsyncGpuSampler(tuple(range(8)), period=2., deadline=7., helper='--gpu-telemetry-helper')
    def terminate(_signal, _frame): raise SystemExit(143)
    old = signal.signal(signal.SIGTERM, terminate)
    unknown_since = None
    try:
        with args.output.open('x', buffering=1) as out:
            while True:
                now = time.monotonic()
                gpus, error = sampler.poll(now, set())
                observed = not error and valid(gpus)
                if observed:
                    unknown_since = None
                elif unknown_since is None:
                    unknown_since = now
                out.write(json.dumps({'wall_time_ns': time.time_ns(), 'monotonic_ns': time.monotonic_ns(),
                                      'gpus': gpus if observed else [],
                                      'status': 'observing' if observed else 'unknown',
                                      'error': error if error else (None if observed else 'invalid GPU telemetry'),
                                      'unknown_seconds': None if observed else now - unknown_since}) + '\n')
                if args.stop_file.exists(): return 0
                time.sleep(args.interval_seconds)
    finally:
        sampler.close()
        signal.signal(signal.SIGTERM, old)


if __name__ == '__main__': raise SystemExit(main())
