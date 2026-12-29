#!/usr/bin/env python3
"""Isolated head-residency pilot supervisor; eight independent attempt process groups."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

B = Path('/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe')
MIN_HEADROOM = 350 * (1 << 30)
CONFIG = 'qwen35_bf16_16128_g32_headparam_vgroup3_screen24'


def create_dirs(dest, results):
    dest.mkdir()
    try: results.mkdir()
    except BaseException:
        dest.rmdir()
        raise


def group_members(pgid, token):
    members = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit(): continue
        try:
            data = (path/'stat').read_text().rsplit(')', 1)[1].split()
            if int(data[2]) != pgid or data[0] == 'Z': continue
            env = (path/'environ').read_bytes().split(b'\0')
            if b'Q35_PILOT_ATTEMPT=' + token.encode() not in env:
                raise RuntimeError(f'foreign pid {path.name} in process group {pgid}')
            members.append(int(path.name))
        except (FileNotFoundError, ProcessLookupError): pass
    return members


def stop_groups(procs, token, grace):
    def send(sig):
        for p in procs:
            if group_members(p.pid, token):
                os.killpg(p.pid, sig)
    send(signal.SIGTERM)
    deadline = time.monotonic()+grace
    while time.monotonic()<deadline:
        if not any(group_members(p.pid, token) for p in procs): return
        time.sleep(.05)
    send(signal.SIGKILL)


def run_ranks(commands, env, dest, token, timeout=1800, grace=15):
    procs=[]; files=[]; codes={}; error=None
    try:
        for i, command in enumerate(commands):
            log=(dest/f'rank{i}.log').open('wb');files.append(log)
            e=env.copy();e.update(Q35_PILOT_ATTEMPT=token, RANK=str(i),LOCAL_RANK=str(i))
            p=subprocess.Popen(command, env=e, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            procs.append(p)
            (dest/f'rank{i}.pid.json').write_text(json.dumps({'pid':p.pid,'pgid':p.pid,'argv':command})+'\n')
        deadline=time.monotonic()+timeout
        while len(codes)<len(procs):
            for i,p in enumerate(procs):
                rc=p.poll()
                if rc is not None and i not in codes:
                    codes[i]=rc; (dest/f'rank{i}.exit').write_text(f'{rc}\n')
                    if rc: error=f'rank {i} exit {rc}'
            if error: break
            if time.monotonic()>=deadline:
                error='timeout';break
            time.sleep(.2)
        if not error and any(group_members(p.pid, token) for p in procs):
            error='rank process group has live descendants after exit'
        if error: stop_groups(procs, token, grace)
    except BaseException:
        stop_groups(procs, token, grace)
        raise
    finally:
        for i,p in enumerate(procs):
            try: rc=p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                stop_groups([p],token,0)
                rc=p.wait(timeout=5)
            codes[i]=rc
            (dest/f'rank{i}.exit').write_text(f'{rc}\n')
        for f in files:f.close()
    return error, codes


def cgroup_limits(path, root, min_headroom):
    path=path.resolve();root=root.resolve()
    if path != root and root not in path.parents: raise ValueError('cgroup path outside mount')
    entries=[]
    while True:
        max_value=(path/'memory.max').read_text().strip()
        current=int((path/'memory.current').read_text().strip())
        if max_value != 'max':
            limit=int(max_value);headroom=limit-current
            entries.append({'path':str(path),'limit':limit,'current':current,'headroom':headroom})
            if headroom < min_headroom: raise RuntimeError(f'insufficient cgroup headroom at {path}: {headroom}')
        if path==root: break
        path=path.parent
    return entries


def clean_distributed_env(env):
    prefixes=('PET_','TORCHELASTIC_','SLURM_','OMPI_','PMI_','PMIX_','MV2_')
    names={'RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','NODE_RANK','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','CUDA_VISIBLE_DEVICES','PYTHONPATH'}
    return {k:v for k,v in env.items() if k not in names and not k.startswith(prefixes)}


def self_test():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);dest=root/'d';result=root/'r';result.mkdir()
        try:create_dirs(dest,result)
        except FileExistsError:pass
        else:raise AssertionError('duplicate results accepted')
        assert not dest.exists()
        result.rmdir();create_dirs(dest,result)
        token='selftest-fail'; env=os.environ.copy()
        commands=[[sys.executable,'-c','import subprocess,sys,time;subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"]);time.sleep(30)'],[sys.executable,'-c','import time;time.sleep(.5);raise SystemExit(17)']]
        err,codes=run_ranks(commands,env,dest,token,timeout=5,grace=.2)
        assert err and codes[1]==17 and codes[0] in (-15,-9), (err,codes)
        dest2=root/'timeout';dest2.mkdir()
        commands=[[sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)']]
        err,codes=run_ranks(commands,env,dest2,'selftest-timeout',timeout=1,grace=.2)
        assert err=='timeout' and codes[0]==-9,(err,codes)
        assert all((dest/f'rank{i}.exit').is_file() for i in (0,1))
        cg=root/'cgroup';cg.mkdir();child=cg/'child';child.mkdir()
        for d,limit,current in ((cg,1000,200),(child,1000,100)):
            (d/'memory.max').write_text(str(limit));(d/'memory.current').write_text(str(current))
        assert len(cgroup_limits(child,cg,700))==2
        try:cgroup_limits(child,cg,850)
        except RuntimeError:pass
        else:raise AssertionError('ancestor memory limit ignored')
        clean=clean_distributed_env({'PET_NNODES':'2','ROLE_RANK':'7','RANK':'9','KEEP':'1'})
        assert clean=={'KEEP':'1'}
        live=root/'interrupt';live.mkdir()
        sub=subprocess.Popen([sys.executable,__file__,'--self-test-interrupt',str(live)])
        deadline=time.monotonic()+5
        while not (live/'rank0.pid.json').exists() and time.monotonic()<deadline:time.sleep(.05)
        assert (live/'rank0.pid.json').exists()
        pid=json.loads((live/'rank0.pid.json').read_text())['pid']
        sub.terminate(); assert sub.wait(timeout=5) != 0
        assert (live/'rank0.exit').exists() and not group_members(pid,'selftest-interrupt')
    print('SELF_TEST_PASS failure, timeout/KILL, exit records and partial directory rollback',flush=True)


def main(label, revision, archive_hash):
    if not re.fullmatch(r'[0-9a-f]{7,40}',revision) or not re.fullmatch(r'[0-9a-f]{64}',archive_hash): raise ValueError('invalid pinned revision or archive hash')
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{5,100}',label): raise ValueError('invalid unique label')
    runtime=Path('/tmp/qwen35-bf16-PXjBhe');runtime.mkdir(exist_ok=True)
    with (runtime/'benchmark.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        if apps.strip():raise RuntimeError('GPU is occupied')
        cgroup_root=Path('/sys/fs/cgroup')
        line=next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
        cgroup_path=cgroup_root / line[3:].lstrip('/')
        limits=cgroup_limits(cgroup_path,cgroup_root,MIN_HEADROOM)
        archive=B/f'head-pilot-{revision}.tar'
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=archive_hash: raise RuntimeError('archive hash mismatch')
        dest=runtime/label;results=B/'results'/label
        create_dirs(dest,results)
        rc=1
        try:
            shutil.copy2(__file__,results/'supervisor.py')
            src=dest/'src';src.mkdir()
            with tarfile.open(archive) as tf:tf.extractall(src,filter='data')
            os.chdir(src)
            flash=B/'flashqla-source'
            flash_commit=subprocess.check_output(['git','-C',str(flash),'rev-parse','HEAD'],text=True).strip()
            if flash_commit!='096bcfc8606d107c88e8b8993a26e199622a32d9':raise RuntimeError('unexpected flashqla commit')
            metadata={'archive_sha256':archive_hash,'label':label,'source':revision,'cgroup_visible_ancestors':limits,'min_cgroup_headroom':MIN_HEADROOM,'hostname':os.uname().nodename,'flashqla_commit':flash_commit,'time_utc':time.time(),'cgroup_max':Path('/sys/fs/cgroup/memory.max').read_text().strip(),'cgroup_current':Path('/sys/fs/cgroup/memory.current').read_text().strip()}
            (results/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
            env=clean_distributed_env(os.environ)
            env.update(PYTHONPATH=f'{B}/causalconv-v170-torch212-sm90/site:{flash}:/tmp/qwen4-kickoff-tilelang.RXWLxo:/tmp/qwen4-kickoff-megatron:{src}/src',PYTORCH_ALLOC_CONF='expandable_segments:True',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',TORCHINDUCTOR_COMPILE_THREADS='2',TORCHINDUCTOR_CACHE_DIR='/tmp/qwen35-bench/inductor-cache',QWEN_SFT_TELEMETRY='1',QWEN_SFT_COMPILE_STATS='1',PYTHONUNBUFFERED='1',QWEN35_HEAD_RESIDENCY_PILOT='1',QWEN35_HEAD_RESIDENCY_SCREEN24='1',LOCAL_WORLD_SIZE='8',WORLD_SIZE='8',NODE_RANK='0',MASTER_ADDR='127.0.0.1',GROUP_RANK='0',ROLE_WORLD_SIZE='8')
            import socket
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));env['MASTER_PORT']=str(sock.getsockname()[1])
            py=B/'runtime-recovery-1741/venv/bin/python'
            command=[str(py),'-u','-m','qwen_sft.train','--config',str(src/'configs/run'/f'{CONFIG}.toml'),'--init',str(B/'init-recovered'),'--out',str(dest/'run'),'--no-checkpoint']
            error,codes=run_ranks([command]*8,env,dest,label)
            (results/'outcome.json').write_text(json.dumps({'error':error,'rank_exits':codes},indent=2)+'\n')
            if error is None and len(codes)==8 and all(v==0 for v in codes.values()):
                # Rank 0 emits loop markers, rank 7 emits native per-step timing.
                native=dest/'native-combined.log'
                native.write_bytes((dest/'rank0.log').read_bytes()+b'\n'+(dest/'rank7.log').read_bytes())
                subprocess.run([str(py),str(src/'tools/audit_training_run.py'),'--run',str(dest/'run'),
                                '--out',str(results/'integrity.json')],env=env,check=True)
                subprocess.run([str(py),str(src/'tools/compare_performance.py'),'--run',label,str(dest/'run'),str(native),
                                '--warmup-steps','4','--peak-bf16-tflops','989.4',
                                '--out',str(results/'performance.json')],env=env,check=True)
                rc=0
        finally:
            for p in list(dest.glob('rank*')) + [dest/'native-combined.log']:
                if p.is_file():shutil.copy2(p,results/p.name)
            if (dest/'run').is_dir():shutil.copytree(dest/'run',results/'run')
            (results/'supervisor.exit').write_text(f'{rc}\n')
        return rc

if __name__=='__main__':
    def interrupted(sig, frame): raise RuntimeError(f'supervisor interrupted by signal {sig}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');parser.add_argument('--self-test-interrupt');parser.add_argument('label',nargs='?');parser.add_argument('--revision');parser.add_argument('--archive-sha256');args=parser.parse_args()
    if args.self_test_interrupt:
        run_ranks([[sys.executable,'-c','import time;time.sleep(30)']],os.environ.copy(),Path(args.self_test_interrupt),'selftest-interrupt',timeout=30,grace=.2)
    elif args.self_test:self_test()
    elif args.label and args.revision and args.archive_sha256:sys.exit(main(args.label,args.revision,args.archive_sha256))
    else:parser.error('label required')
