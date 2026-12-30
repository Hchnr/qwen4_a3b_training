"""CPU-only fault contract for a copied progress watcher and strict supervisor."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--progress-source', required=True, type=Path)
    p.add_argument('--supervisor-source', required=True, type=Path)
    p.add_argument('--duration', type=float, default=33)
    args = p.parse_args()
    if not 31 <= args.duration <= 50:
        p.error('duration must exceed the production 30-second stale threshold')
    spec = importlib.util.spec_from_file_location('contract_supervisor', args.supervisor_source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix='flash-progress-contract-', dir='/tmp') as directory:
        root = Path(directory)
        fake = root / 'nvidia-smi'
        fake.write_text('#!/usr/bin/python3\nimport signal,time\n'
                        'signal.signal(signal.SIGTERM,signal.SIG_IGN)\ntime.sleep(90)\n')
        fake.chmod(0o700)
        log = root / 'train.log'; log.write_text('')
        events = root / 'progress.jsonl'
        env = dict(os.environ, PATH=str(root) + ':' + os.defpath, CUDA_VISIBLE_DEVICES='')
        target = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, start_new_session=True)
        gpu_observer = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'],
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, start_new_session=True)
        watcher = None
        try:
            watcher = subprocess.Popen([sys.executable, str(args.progress_source), '--pid', str(target.pid),
                '--train-log', str(log), '--gpu-indices', '0', '--events', str(events),
                '--interval-seconds', '1', '--timeout-seconds', '180', '--startup-seconds', '10'],
                env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True)
            start_ticks, state = module.proc_identity(watcher.pid)
            if state in ('Z', 'X', 'x'):
                raise RuntimeError('test watcher failed to start')
            watch = module.Watch(module.Identity('progress', watcher.pid, start_ticks), events)
            gpu_ticks, _ = module.proc_identity(gpu_observer.pid)
            gpu_events = root / 'gpu.jsonl'; gpu_events.write_text('sample\n')
            gpu_watch = module.Watch(module.Identity('gpu', gpu_observer.pid, gpu_ticks), gpu_events)
            guard = module.Supervisor([watch, gpu_watch], [], root / 'abort', 30, time.monotonic_ns())
            start = time.monotonic()
            while time.monotonic() - start < args.duration:
                with gpu_events.open('a') as stream:
                    stream.write('sample\n')
                reason = guard.check(time.monotonic_ns())
                if reason is not None:
                    raise RuntimeError('supervisor unexpectedly rejected a live progress watcher: ' + reason)
                time.sleep(.2)
            rows = [json.loads(line) for line in events.read_text().splitlines()]
            if len(rows) < 25 or not any(any('GPU query' in x for x in r.get('observation_gaps', [])) for r in rows):
                raise RuntimeError('hung GPU helper did not yield sufficient ongoing observations')
            gpu_observer.terminate()
            gpu_observer.wait(timeout=5)
            if guard.check(time.monotonic_ns()) != 'gpu exited or identity changed':
                raise RuntimeError('independent GPU observer death was not detected')
            guard = module.Supervisor([watch], [], root / 'abort', 30, time.monotonic_ns())
            os.kill(watcher.pid, signal.SIGSTOP)
            time.sleep(.2)
            if guard.check(time.monotonic_ns()) is not None:
                raise RuntimeError('observer unexpectedly failed before the stale interval')
            stale = guard.check(time.monotonic_ns() + 31_000_000_000)
            if stale != 'progress samples stale':
                raise RuntimeError('stopped live observer was not detected as stale')
            os.kill(watcher.pid, signal.SIGCONT)
            watcher.terminate()
            watcher.wait(timeout=8)
            dead = guard.check(time.monotonic_ns())
            if dead != 'progress exited or identity changed':
                raise RuntimeError('exited observer was not detected')
            print(json.dumps({'status': 'PASS', 'duration_seconds': round(time.monotonic() - start, 2),
                              'progress_samples': len(rows), 'hung_gpu_query_observed': True,
                              'live_stale_detected': True, 'observer_exit_detected': True,
                              'gpu_observer_exit_detected': True,
                              'scope': 'self-created CPU processes, fake GPU query, no GPU context'}))
        finally:
            if watcher is not None and watcher.poll() is None:
                try:
                    os.kill(watcher.pid, signal.SIGCONT)
                    watcher.terminate()
                    watcher.wait(timeout=8)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    watcher.kill()
                    watcher.wait()
            if target.poll() is None:
                target.terminate()
                target.wait(timeout=5)
            if gpu_observer.poll() is None:
                gpu_observer.terminate()
                gpu_observer.wait(timeout=5)


if __name__ == '__main__':
    main()
