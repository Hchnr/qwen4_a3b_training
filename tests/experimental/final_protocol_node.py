"""One node of an isolated WORLD16 CPU/Gloo final-protocol fault test.

Uses the real rank guard and supervisor, with no GPUs visible. It is an
explicit test fixture, never a training launcher. It only signals processes
that it launched or whose PID/starttime was registered by its own guard.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SUPPORT = ROOT / 'tools/experimental/diagnostic_supervision'
sys.path.insert(0, str(SUPPORT))
from local_supervisor import Identity, proc_identity, safe_sigterm
from observer_cleanup import cleanup as cleanup_observers

TICK = '''
import pathlib, sys, time
path, trigger, kind = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
with path.open('a') as stream:
 while True:
  if kind != 'gpu' or not trigger.exists(): stream.write('sample\\n'); stream.flush()
  time.sleep(.1)
'''


def stop_child(proc):
    if proc is None: return
    if proc.poll() is None: proc.terminate()
    try: proc.wait(timeout=15)
    except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--node', required=True, type=int, choices=(0, 1))
    p.add_argument('--master', required=True)
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--peer-port', required=True, type=int)
    p.add_argument('--case', required=True, choices=('success', 'skip', 'nan', 'pending', 'disappear',
                                                       'bad_marker', 'bad_identity', 'term',
                                                       'exit_abort', 'exit_gpu_dead', 'exit_marker'))
    p.add_argument('--run-id', required=True)
    p.add_argument('--token-file', required=True, type=Path)
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--python', required=True)
    p.add_argument('--guard-mode', choices=('0', 'native4k-ce64'), default='0')
    args = p.parse_args()
    if not args.work.is_absolute() or not args.work.is_relative_to('/tmp'):
        p.error('work must be an absolute /tmp directory')
    args.work.mkdir(mode=0o700)
    output = args.work / 'training'; output.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', QWEN_FLASH_QSA_DENSE_IMPLICIT='0',
        QWEN_FLASH_FINAL_GATE_RUN_ID=args.run_id, FINAL_TEST_OUTPUT=str(output), FINAL_TEST_CONTROL=str(args.work),
        FINAL_TEST_CASE=args.case, GLOO_SOCKET_IFNAME='eth0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        PYTHONPATH=f'{ROOT / "src"}:{ROOT / "tests/experimental"}:/tmp/qwen4-kickoff-megatron')
    if args.guard_mode == 'native4k-ce64': env['QWEN_FLASH_CE_CHUNK_TOKENS'] = '64'
    config = {'qsa_mode': args.guard_mode, 'local_world_size': 8, 'absolute_timeout_seconds': 110,
        'module': 'final_protocol_fake_rank', 'module_args': [],
        'torchrun_args': ['--nnodes=2', '--nproc-per-node=8', f'--node-rank={args.node}',
                          f'--master-addr={args.master}', f'--master-port={args.port}', '--max-restarts=0']}
    (args.work/'config.json').write_text(json.dumps(config))
    handles, watchers = [], []
    observer_starts = {}
    original_registry = None
    guard = sup = launcher = None
    summary = {'case': args.case, 'node': args.node, 'status': 'INCOMPLETE'}
    try:
        for name in ('memory', 'gpu', 'progress'):
            proc = subprocess.Popen(['/usr/bin/python3', '-c', TICK, str(args.work/f'{name}.jsonl'),
                                     str(args.work/'simulate-observer-stale'), name], env=env)
            watchers.append(proc)
        launcher = subprocess.Popen(['/usr/bin/python3', '-c', 'import time; time.sleep(120)'], env=env)
        guard_log = (args.work/'guard.log').open('wb'); handles.append(guard_log)
        guard = subprocess.Popen([args.python, str(SUPPORT/'runtime_guard.py'), str(args.work),
                                  str(args.work/'config.json')], env=env, stdout=guard_log, stderr=subprocess.STDOUT)
        sup_command = ['/usr/bin/python3', str(SUPPORT/'local_supervisor.py')]
        for name, proc in zip(('memory', 'gpu', 'progress'), watchers, strict=True):
            start, _ = proc_identity(proc.pid)
            observer_starts[name] = start
            sup_command += ['--watch', f'{name}:{proc.pid}:{start}:{args.work/name}.jsonl']
        for name, proc in (('launcher', launcher), ('torchrun', guard)):
            start, _ = proc_identity(proc.pid)
            sup_command += ['--target', f'{name}:{proc.pid}:{start}']
        sup_command += ['--abort-file', str(args.work/'memory.abort.json'),
            '--stop-file', str(args.work/'supervisor.stop'), '--log', str(args.work/'supervisor.jsonl'),
            '--stale-seconds', '1', '--interval-seconds', '.1', '--final-run-id', args.run_id,
            '--final-output', str(output), '--final-stop-step', '60', '--final-node', str(args.node),
            '--final-peer-host', args.master, '--final-peer-port', str(args.peer_port),
            '--final-token-file', str(args.token_file), '--final-grace-seconds', '8']
        sup_log = (args.work/'supervisor.stdout').open('wb'); handles.append(sup_log)
        sup = subprocess.Popen(sup_command, env=env, stdout=sup_log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 70
        while not (args.work/'ranks-ready.json').exists():
            if guard.poll() is not None or sup.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('guard or supervisor failed before local rank registration')
            time.sleep(.05)
        registry_path = args.work/'rank-identities.json'
        registry = json.loads(registry_path.read_text())
        original_registry = json.loads(json.dumps(registry))
        if args.case == 'bad_identity' and args.node == 1:
            registry['ranks']['7']['starttime'] += 1
            registry_path.write_text(json.dumps(registry))
        (args.work/'supervisor.ready').touch()
        if args.case == 'term' and args.node == 1:
            time.sleep(1); guard.terminate()
        exit_race = args.case in ('exit_abort', 'exit_gpu_dead', 'exit_marker')
        if exit_race and args.node == 1:
            # Freeze only this fixture's supervisor *after* peer authentication,
            # then let all 16 ranks and their owner finish. Inject the fault before
            # resuming the supervisor: both guard exit and fault are visible in
            # its same next observation, with no training process affected.
            deadline = time.monotonic() + 70
            while not (output/'exit_phase_peer.json').exists():
                if guard.poll() is not None or sup.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('final peer not authenticated before injected race')
                time.sleep(.02)
            sup.send_signal(signal.SIGSTOP)
            guard_rc = guard.wait(timeout=40)
            if guard_rc != 0: raise RuntimeError('guard failed before injected exit race')
            if args.case == 'exit_abort': (args.work/'memory.abort.json').write_text('injected')
            if args.case == 'exit_gpu_dead': watchers[1].terminate(); watchers[1].wait(timeout=5)
            if args.case == 'exit_marker': (output/'exit_phase_world16.json').write_text('{}\n')
            sup.send_signal(signal.SIGCONT)
        try: guard_rc = guard.wait(timeout=95)
        except subprocess.TimeoutExpired:
            guard.terminate(); guard_rc = guard.wait(timeout=20)
        try: sup_rc = sup.wait(timeout=15)
        except subprocess.TimeoutExpired:
            sup.terminate(); sup_rc = sup.wait(timeout=5)
        result_file = args.work/'result.json'
        result = json.loads(result_file.read_text()) if result_file.exists() else None
        roots = [('gpu', watchers[1].pid, observer_starts['gpu']),
                 ('progress', watchers[2].pid, observer_starts['progress'])]
        if args.case == 'exit_gpu_dead' and args.node == 1:
            if watchers[1].poll() is None: raise RuntimeError('fault GPU observer survived')
            roots = roots[1:]
        observer_result = cleanup_observers(roots, owner_pid=os.getpid())
        records = [json.loads(s) for s in (args.work/'supervisor.jsonl').read_text().splitlines()]
        marker = (output/'exit_phase_world16.json').exists()
        release = (output/'exit_phase_peer.json').exists()
        summary.update(guard_rc=guard_rc, supervisor_rc=sup_rc, guard_result=result,
                       marker=marker, peer_release=release,
                       supervisor_reasons=[r['reason'] for r in records if 'reason' in r],
                       stale_simulated=(args.work/'simulate-observer-stale').exists(),
                       observer_cleanup=observer_result)
        if observer_result['status'] != 'CLEAN':
            raise RuntimeError('observer cleanup did not prove a clean process tree')
        if args.case == 'success' or (exit_race and args.node == 0):
            if (guard_rc != 0 or sup_rc != 0 or not marker or not release
                    or not summary['stale_simulated'] or not result or result.get('status') != 'CLEAN_EXIT_ECHILD'
                    or any('reason' in r for r in records)):
                raise RuntimeError('successful final-gate scenario failed')
        elif exit_race:
            if guard_rc != 0 or sup_rc == 0 or not release or not summary['supervisor_reasons']:
                raise RuntimeError('concurrent supervision failure was not propagated')
        else:
            if guard_rc == 0 or release:
                raise RuntimeError('fault scenario was incorrectly released or successful')
        summary['status'] = 'PASS'
    except Exception as exc:
        summary['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if sup is not None and sup.poll() is None: sup.send_signal(signal.SIGCONT)
        stop_child(guard); stop_child(sup); stop_child(launcher)
        for proc in watchers: stop_child(proc)
        for stream in handles: stream.close()
        survivors = []
        registry_path = args.work/'rank-identities.json'
        if original_registry is not None or registry_path.exists():
            registry = original_registry or json.loads(registry_path.read_text())
            for row in registry.get('ranks', {}).values():
                current = proc_identity(row['pid'])
                if current is not None and current[0] == row['starttime']:
                    survivors.append({'pid': row['pid'], 'state': current[1]})
                    if current[1] not in ('Z', 'X', 'x'):
                        try: safe_sigterm(Identity('registered-test-rank', row['pid'], row['starttime']))
                        except (ProcessLookupError, OSError): pass
        summary['registered_survivors'] = survivors
        if survivors: summary['status'] = 'INCOMPLETE'
        (args.work/'test-summary.json').write_text(json.dumps(summary, sort_keys=True, indent=2) + '\n')
        print(json.dumps({'node': args.node, 'case': args.case, 'status': summary['status'],
                          'guard_rc': summary.get('guard_rc'), 'supervisor_rc': summary.get('supervisor_rc'),
                          'survivor_count': len(survivors)}, sort_keys=True), flush=True)
    return 0 if summary['status'] == 'PASS' else 1


if __name__ == '__main__': sys.exit(main())
