#!/usr/bin/env python3
"""Two-rank launcher-leader + outer + torchrun signal contract; never an MFU test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import stat
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SUPERVISION = ROOT / 'tools/experimental/diagnostic_supervision'
WORKLOAD = ROOT / 'tests/experimental/signal_trace_contract/rank_workload.py'
EXPECTED_PYTHON = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'


def wait_path(path, process, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists(): return
        if process.poll() is not None: raise RuntimeError(f'case exited {process.returncode} before {path.name}')
        time.sleep(.05)
    raise TimeoutError(path.name)


def wait_locks_free(lockroot, devices):
    import fcntl
    held = []
    try:
        for prefix in ('qwen-selective-gpu', 'qwen-expert-retain-gpu'):
            for i in devices:
                fd = os.open(lockroot / f'{prefix}{i}.lock', os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
                held.append(fd); fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        for fd in held: os.close(fd)


def run_case(out, runner, binary_sha, backend, lockroot, name, devices, inject_peer_term=False, precast_mode='0', world_mode_case='consistent'):
    case = out / name; case.mkdir(mode=0o700)
    (case/'supervisor.ready').touch(mode=0o600)
    cfg = {'local_world_size': 2, 'qsa_mode': '1', 'qsa_precast_mode': precast_mode, 'absolute_timeout_seconds': 120,
           'module': 'rank_workload', 'module_args': [], 'torchrun_args': ['--standalone','--nnodes=1','--nproc-per-node=2'],
           'signal_tracer_sha256': binary_sha}
    (case/'config.json').write_text(json.dumps(cfg))
    env = dict(os.environ, QWEN_FLASH_QSA_DENSE_IMPLICIT='1', QWEN_FLASH_QSA_PRECAST_TEACHER=precast_mode, QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1',
               SIGNAL_CONTRACT_BACKEND=backend, SIGNAL_CONTRACT_OUT=str(case), SIGNAL_CONTRACT_HOLD='0',
               SIGNAL_CONTRACT_WORLD_MODE=world_mode_case,
               CUDA_VISIBLE_DEVICES=','.join(map(str,devices)) if backend=='nccl' else '', PYTHONPATH=str(runner),
               CONTRACT_DEVICES=','.join(map(str,devices)),
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', CONTRACT_CASE=str(case),
               CONTRACT_RUNNER=str(runner), CONTRACT_LOCKROOT=str(lockroot), CONTRACT_PARENT=str(os.getpid()),
               CONTRACT_BACKEND=backend, CONTRACT_PYTHON=EXPECTED_PYTHON)
    with (case/'driver.stdout').open('x') as stdout, (case/'driver.stderr').open('x') as stderr:
        proc = subprocess.Popen([sys.executable, str(runner/'contract_supervisor.py'), str(case), str(runner),
                                 str(lockroot), binary_sha], env=env, stdout=stdout, stderr=stderr)
        try:
            wait_path(case/'launcher-trace-ready-node0.json', proc)
            wait_path(case/'preflight.ready', proc)
            ready = json.loads((case/'launcher-trace-ready-node0.json').read_text())
            shell = ready['shell_pid']; shell_start = ready['shell_start']
            if int((case/'preflight.pid').read_text()) != shell: raise RuntimeError('preflight shell PID mismatch')
            if name != 'proof_term':
                (case/'proceed').touch(mode=0o600)
                wait_path(case/'runtime.pid', proc)
                if int((case/'runtime.pid').read_text()) != shell: raise RuntimeError('shell exec changed PID')
                wait_path(case/'ready.json', proc)
                for rank in range(2): wait_path(case/f'workload-rank-{rank}.json', proc)
                observations=[json.loads((case/f'workload-rank-{rank}.json').read_text()) for rank in range(2)]
                expected='rejected' if world_mode_case=='mixed' else 'accepted'
                if any(x.get('mode_result')!=expected or x.get('training_entered') is not False for x in observations):
                    raise RuntimeError('WORLD precast check did not match expected result')
                expected_modes={precast_mode} if world_mode_case=='consistent' else {'0','1'}
                if {x.get('precast_actual') for x in observations}!=expected_modes:
                    raise RuntimeError('WORLD precast test did not exercise expected modes')
                inner = json.loads((case/'ready.json').read_text())
                status = Path(f"/proc/{inner['agent']}/status").read_text()
                if int(next(x.split()[1] for x in status.splitlines() if x.startswith('TracerPid:'))) != inner['tracer']:
                    raise RuntimeError('torchrun tracer identity mismatch')
            if name == 'proof_term' and inject_peer_term:
                events_path=case/'peer-worker-events-node0.jsonl'
                wait_path(events_path,proc)
                deadline=time.monotonic()+10;worker_pid=None
                while time.monotonic()<deadline:
                    rows=[json.loads(line) for line in events_path.read_text().splitlines()]
                    started=[row for row in rows if row.get('phase')=='signal_wait_ready']
                    if started:worker_pid=started[0]['worker_pid'];break
                    time.sleep(.01)
                if worker_pid is None:raise RuntimeError('peer worker did not become ready')
                stat_path=Path(f'/proc/{worker_pid}/stat');x=stat_path.read_text();f=x[x.rfind(')')+2:].split()
                if int(f[1])!=ready['supervisor_pid']:raise RuntimeError('peer worker parent mismatch')
                start=int(f[19]);fd=os.pidfd_open(worker_pid)
                try:
                    x=stat_path.read_text();f=x[x.rfind(')')+2:].split()
                    if int(f[1])!=ready['supervisor_pid'] or int(f[19])!=start:raise RuntimeError('peer worker identity changed')
                    signal.pidfd_send_signal(fd,signal.SIGTERM)
                finally:os.close(fd)
                deadline=time.monotonic()+5
                while time.monotonic()<deadline:
                    rows=[json.loads(line) for line in events_path.read_text().splitlines()]
                    if any(row.get('phase')=='worker_signal' for row in rows):break
                    time.sleep(.01)
                else:raise RuntimeError('peer worker did not record TERM')
            if name == 'normal':
                (case/'workload-release').touch(mode=0o600)
            else:
                fd = os.pidfd_open(shell)
                try:
                    x = Path(f'/proc/{shell}/stat').read_text(); fields = x[x.rfind(')')+2:].split()
                    if int(fields[19]) != shell_start: raise RuntimeError('shell identity changed')
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                finally: os.close(fd)
            rc = proc.wait(timeout=120)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    raise RuntimeError('supervisor did not prove cleanup; locks remain held')
    result = json.loads((case/'launcher-supervisor-result-node0.json').read_text())
    if not result['tree_empty_echild'] or not result['locks_retained_until_echild'] or result['errors']:
        raise RuntimeError(f'launcher supervisor did not prove cleanup: {result}')
    if name == 'normal':
        if rc != 0 or result['status'] != 'CLEAN_EXIT_ECHILD': raise RuntimeError('normal launcher case failed')
    else:
        if rc == 0 or result['status'] != 'INCOMPLETE': raise RuntimeError('signal case did not fail closed')
        ev = [json.loads(x) for x in (case/'launcher-signal-events-node0.jsonl').read_text().splitlines()]
        term = [x for x in ev if x.get('type')=='signal' and x.get('signal')==signal.SIGTERM]
        if len(term)!=1 or term[0]['sender_pid']!=os.getpid(): raise RuntimeError('launcher sender mismatch')
        if name == 'train_term':
            outer = json.loads((case/'outer-signal-result.json').read_text())
            if not outer['tree_empty_echild']: raise RuntimeError('outer ECHILD missing')
            ev = [json.loads(x) for x in (case/'outer-signal-events.jsonl').read_text().splitlines()]
            if not any(x.get('signal')==signal.SIGTERM and x.get('sender_pid')==shell and x.get('forwarded') for x in ev):
                raise RuntimeError('launcher-to-outer signal propagation missing')
    if name != 'proof_term':
        rows = [json.loads((case/f'workload-rank-{r}.json').read_text()) for r in range(2)]
        expected_mode_result='rejected' if world_mode_case=='mixed' else 'accepted'
        def expected_row(rank):
            actual = ('0' if precast_mode == '1' else '1') if world_mode_case == 'mixed' and rank == 1 else precast_mode
            return {'rank':rank,'world':2,'sum':3,'backend':backend,'tracer_pid':0,
                    'precast_actual':actual,'mode_result':expected_mode_result,
                    'world_mode_case':world_mode_case,'training_entered':False}
        if any(row != expected_row(rank) for rank,row in enumerate(rows)):
            raise RuntimeError('rank collective result or tracer identity mismatch')
    if os.environ.get('QWEN_FLASH_SSH_PEER_OBSERVE') == '1':
        peer = json.loads((case/'peer-snapshot-status-node0.json').read_text())
        if not peer['worker_reaped'] or peer['identity_proven'] or peer['endpoint_proven']:
            raise RuntimeError('peer worker cleanup or proof boundary violated')
        phases_rows=[json.loads(line) for line in (case/'peer-worker-events-node0.jsonl').read_text().splitlines()]
        phases=[row['phase'] for row in phases_rows]
        if not phases or phases[0] != 'worker_start':raise RuntimeError('peer worker start missing')
        if name=='proof_term' and inject_peer_term:
            sig=[row for row in phases_rows if row.get('phase')=='worker_signal']
            if (peer.get('worker_exit_signal')!=signal.SIGTERM or peer.get('manager_signals')
                    or len(sig)!=1 or sig[0].get('sender_pid')!=os.getpid()):
                raise RuntimeError('peer worker TERM observation or attribution mismatch')
            snapshots=[row for row in phases_rows if row.get('phase')=='sender_snapshot']
            if len(snapshots)!=1:raise RuntimeError('peer worker snapshot result missing')
            snap=snapshots[0].get('snapshot',snapshots[0])
            if snap.get('identity_proven') is not False or snap.get('coverage_complete') is not False:
                raise RuntimeError('peer worker snapshot makes unsupported proof claim')
        else:
            if peer.get('worker_exit_code') != 0 or peer.get('worker_exit_signal') is not None:
                raise RuntimeError('peer worker exit not recorded cleanly')
            if name == 'normal' and ('idle_shutdown' not in phases or peer['status'] != 'not_requested'):
                raise RuntimeError('idle peer worker sampled')
            if name != 'normal' and ('request_received' not in phases or 'response_sent' not in phases):
                raise RuntimeError('peer worker signal stages missing')
            if name != 'normal' and (peer['status'] not in ('unknown','observed') or peer.get('source_layer') != 'shell'):
                raise RuntimeError(f'peer signal result missing: {peer}')
        if peer['status'] == 'observed':
            private=case/'peer-snapshot-private-node0.json'
            st=private.lstat()
            if not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode)!=0o600 or st.st_uid!=os.geteuid():
                raise RuntimeError('peer private file permissions invalid')
    wait_locks_free(lockroot,devices)
    return result['status']


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--backend',choices=('gloo','nccl'),required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--devices',default='0,1');ap.add_argument('--precast-mode',choices=('0','1'),default='0');ap.add_argument('--world-mode-case',choices=('consistent','mixed'),default='consistent');ap.add_argument('--inject-peer-worker-term',action='store_true');a=ap.parse_args()
    devices=tuple(int(x) for x in a.devices.split(','))
    if len(devices)!=2 or len(set(devices))!=2 or any(x<0 or x>7 for x in devices): raise ValueError('expected two distinct device indexes')
    if sys.executable != EXPECTED_PYTHON: raise ValueError('use exact pinned venv python')
    if not a.out.is_absolute() or not a.out.is_relative_to('/tmp') or a.out.exists() or a.out.parent.resolve(strict=True)!=a.out.parent:
        raise ValueError('out must be a new node-local directory')
    a.out.mkdir(mode=0o700); runner=a.out/'runner'; runner.mkdir(mode=0o700)
    for name in ('launcher_signal_supervisor.py','preheld_gpu_locks.py','outer_signal_observer.py','signal_wait_outer_guard.py',
                 'runtime_guard.py','rank_gate.py','precast_mode.py','rank_parent_death.py','exec_guard.py','exec_agent.py',
                 'ssh_peer_async.py','ssh_peer_worker.py','ssh_peer_snapshot.py','signal_sender_snapshot.py'):
        shutil.copyfile(SUPERVISION/name,runner/name)
    shutil.copyfile(WORKLOAD,runner/'rank_workload.py')
    shutil.copyfile(ROOT/'src/qwen_sft/megatron/flash_next/world_modes.py',runner/'world_modes.py')
    binary=runner/'signal_trace_proxy'
    subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2',str(SUPERVISION/'signal_trace_proxy.c'),'-o',str(binary)],check=True,timeout=30)
    digest=hashlib.sha256(binary.read_bytes()).hexdigest()
    (runner/'contract_supervisor.py').write_text('''import os,sys\nfrom pathlib import Path\nfrom launcher_signal_supervisor import supervise\ncase,runner,locks=map(Path,sys.argv[1:4]);digest=sys.argv[4]\nraise SystemExit(supervise(base=case,node=0,proxy=runner/"signal_trace_proxy",proxy_sha256=digest,command=["bash",str(runner/"preflight.sh")],lock_root=locks,devices=[int(x) for x in os.environ["CONTRACT_DEVICES"].split(",")],expected_parent=int(os.environ["CONTRACT_PARENT"])))\n''')
    (runner/'gate.py').write_text('''import os,subprocess\nfrom pathlib import Path\nfrom preheld_gpu_locks import verify\ndevices=[int(x) for x in os.environ["CONTRACT_DEVICES"].split(",")]\nverify(Path(os.environ["CONTRACT_LOCKROOT"]),devices,[int(x) for x in os.environ["QWEN_FLASH_SUPERVISOR_LOCK_FDS"].split(",")])\nif os.environ["CONTRACT_BACKEND"]=="nccl":\n q=lambda x:subprocess.check_output(["nvidia-smi",x,"--format=csv,noheader,nounits"],text=True,timeout=10).splitlines()\n rows={int(a):(u,int(m),int(v)) for a,u,m,v in ([t.strip() for t in s.split(",")] for s in q("--query-gpu=index,uuid,memory.used,utilization.gpu"))}\n selected={rows[i][0] for i in devices}\n if any(rows[i][1]>3 or rows[i][2]!=0 for i in devices):raise SystemExit("selected GPU busy")\n if any(x.split(",")[0].strip() in selected for x in q("--query-compute-apps=gpu_uuid,pid") if x.strip()):raise SystemExit("selected GPU compute process")\n''')
    (runner/'preflight.sh').write_text('''#!/usr/bin/env bash\nset -eu\n"$CONTRACT_PYTHON" "$CONTRACT_RUNNER/gate.py"\nprintf '%s\\n' "$$" > "$CONTRACT_CASE/preflight.pid"\ntrap 'exit 143' TERM INT HUP\ntouch "$CONTRACT_CASE/preflight.ready"\nwhile [ ! -f "$CONTRACT_CASE/proceed" ]; do sleep .05; done\nexec bash "$CONTRACT_RUNNER/runtime.sh"\n''')
    (runner/'runtime.sh').write_text('''#!/usr/bin/env bash\nset -u\nprintf '%s\\n' "$$" > "$CONTRACT_CASE/runtime.pid"\njob=\nfinish() { rc=$?; trap - EXIT TERM INT HUP; if [ -n "$job" ]; then kill -TERM "$job" 2>/dev/null || :; wait "$job" 2>/dev/null || :; fi; exit "$rc"; }\ntrap finish EXIT\ntrap 'exit 143' TERM INT HUP\nQWEN_FLASH_EXPECTED_LAUNCHER_PID=$$ "$CONTRACT_PYTHON" "$CONTRACT_RUNNER/signal_wait_outer_guard.py" "$CONTRACT_CASE" "$CONTRACT_CASE/config.json" > "$CONTRACT_CASE/outer.log" 2>&1 &\njob=$!\nwait "$job"; rc=$?; job=\nexit "$rc"\n''')
    if a.backend=='gloo': lockroot=a.out/'locks';lockroot.mkdir(mode=0o700)
    else: lockroot=Path('/tmp')
    cases=('normal',) if a.world_mode_case=='mixed' else ('proof_term','normal','train_term')
    results={name:run_case(a.out,runner,digest,a.backend,lockroot,name,devices,a.inject_peer_worker_term,a.precast_mode,a.world_mode_case) for name in cases}
    summary={'status':'PASS','backend':a.backend,'qsa_precast_mode':a.precast_mode,'world_mode_case':a.world_mode_case,'binary_sha256':digest,'cases':results,
             'scope':'two ranks tiny collective; no model or MFU', 'shell_scope':'leader only; no descendant tracing',
             'supervisor_sigkill':'unknown; independently verify descendants and locks'}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary))


if __name__=='__main__': main()
