#!/usr/bin/env python3
"""CPU-only fake-Nsight test of the actual v6 guard/rank-gate integration.

Usage: python flash_next_guard_nsys_cpu_smoke.py BUNDLE NEW_OUTPUT_DIRECTORY
No GPU or external worker is used. BUNDLE is read-only; all artifacts are local.
Fake Nsight execs the target and a lightweight fake torchrun launches both ranks.
This is not the required real torchrun, CUDA/FSDP, TERM or 16-rank test.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
VENV = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def run_case(source, output, *, fail):
    case = output / ('failure' if fail else 'success')
    case.mkdir(mode=0o700)
    for name in ('rank_gate.py', 'runtime_guard.py'):
        shutil.copy2(source / name, case / name)
    (case/'exec_agent.py').write_text('''import os,subprocess,sys,time
gate=sys.argv[-1]
children=[subprocess.Popen([sys.executable,gate],env={**os.environ,"RANK":str(i),"LOCAL_RANK":str(i),"WORLD_SIZE":"2"}) for i in range(2)]
while any(c.poll() is None for c in children):
 if any(c.poll() not in (None,0) for c in children):
  for c in children:
   if c.poll() is None: c.terminate()
  break
 time.sleep(.05)
rc=[c.wait() for c in children]
sys.exit(0 if all(x==0 for x in rc) else 1)
''')
    for name in ('flash_next_nsys_post_guard.py', 'flash_next_nsys_rank_exec.py'):
        shutil.copy2(ROOT / 'tools' / name, case / name)
    patch = ROOT / 'tests/experimental/FLASH_NEXT_NSYS_V6_GATE.patch'
    subprocess.run(['patch', '--quiet', '-p1', '--input', str(patch)], cwd=case, check=True)
    (case / 'supervisor.ready').touch()
    fake_nsys = case / 'fake_nsys.py'
    fake_nsys.write_text(f'''#!{VENV}\nimport json,os,sys\nfrom pathlib import Path\nPath(os.environ["FAKE_NSYS_RECORD"]).write_text(json.dumps({{"pid":os.getpid(),"guard_token_present":"GUARD_TOKEN" in os.environ}}))\nassert sys.argv[1]=="launch" and sys.argv[4]=="--wait=primary"\nos.execv(sys.argv[5],sys.argv[5:])\n''')
    fake_nsys.chmod(0o700)
    (case / 'fake_training.py').write_text('''import json,os,sys,time\nfrom pathlib import Path\nr=int(os.environ["RANK"])\nPath(os.environ["FAKE_RANK_DIR"],f"rank{{r}}.json").write_text(json.dumps({"pid":os.getpid(),"guard_token_present":"GUARD_TOKEN" in os.environ}))\nif r==1 and os.environ["FAKE_FAIL"]=="1": sys.exit(17)\ntime.sleep(1)\n'''.replace('rank{{r}}', 'rank{r}'))
    cfg = {'local_world_size': 2, 'qsa_mode': '1', 'absolute_timeout_seconds': 120,
           'torchrun_args': ['--nnodes=1','--nproc-per-node=2','--node-rank=0',
                             '--master-addr=127.0.0.1',f'--master-port={port()}',
                             '--max-restarts=0'],
           'module': 'fake_training', 'module_args': []}
    (case/'config.json').write_text(json.dumps(cfg))
    e = {**os.environ, 'QWEN_FLASH_QSA_DENSE_IMPLICIT': '1', 'QWEN_FLASH_NSYS': '1',
         'QWEN_FLASH_NSYS_RANK': '1', 'QWEN_FLASH_NSYS_SESSION': 'fake_guard_test',
         'QWEN_FLASH_NSYS_MARKER': str(case/'target.json'), 'QWEN_FLASH_NSYS_BIN': str(fake_nsys),
         'QWEN_FLASH_ADAMW_NVTX': '1', 'QWEN_FLASH_ADAMW_NVTX_RANK': '1',
         'FAKE_NSYS_RECORD': str(case/'nsys.json'), 'FAKE_RANK_DIR': str(case),
         'FAKE_FAIL': '1' if fail else '0', 'OMP_NUM_THREADS': '1',
         'OPENBLAS_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(case)}
    log = (case/'guard.log').open('wb')
    p = subprocess.Popen([VENV, str(case/'runtime_guard.py'), str(case), str(case/'config.json')],
                         env=e, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        rc = p.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        raise
    finally:
        log.close()
    result = json.loads((case/'result.json').read_text())
    ready = json.loads((case/'ranks-ready.json').read_text())
    target = json.loads((case/'target.json').read_text())
    ns = json.loads((case/'nsys.json').read_text())
    r1 = json.loads((case/'rank1.json').read_text())
    assert ready['registered'] == [0,1]
    assert target['target_rank'] == 1 and target['world_size'] == 2
    assert target['pid'] == ns['pid'] == r1['pid']
    assert not ns['guard_token_present'] and not r1['guard_token_present']
    assert result['tree_empty_echild'] is True
    if fail:
        assert rc != 0 and result['status'] == 'INCOMPLETE'
    else:
        assert rc == 0 and result['status'] == 'CLEAN_EXIT_ECHILD'
        assert (case/'rank0.json').exists()
    return {'case': case.name, 'rc': rc, 'status': result['status'],
            'target_rank': target['target_rank'], 'same_pid': True,
            'guard_token_absent_in_profiled_process': True,
            'tree_empty_echild': result['tree_empty_echild']}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    if not source.is_dir() or not source.is_absolute() or not output.is_absolute() or not output.is_relative_to('/tmp') or output.exists():
        raise ValueError('existing source and new node-local /tmp output required')
    output.mkdir(mode=0o700)
    result = [run_case(source, output, fail=False), run_case(source, output, fail=True)]
    (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
