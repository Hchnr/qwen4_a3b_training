"""Bounded two-rank NCCL fault contract under an already locked outer subreaper.

Two real ranks perform all-reduces and publish committed-step traces. Six
static fixture traces fill the production monitor's eight-rank local layout;
only ranks 0 and 1 represent GPU work. This is not a throughput benchmark.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def rank_main(base):
    import torch
    import torch.distributed as dist
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    step = 0
    while True:
        if (base/'fatal').exists() and rank == 0:
            os._exit(17)
        if (base/'stall').exists():
            time.sleep(.2)
            continue
        t = torch.ones(32, device=f'cuda:{rank}')
        dist.all_reduce(t)
        torch.cuda.synchronize()
        if float(t[0]) != 2.:
            raise RuntimeError('incorrect all-reduce')
        step += 1
        row = {'rank': rank, 'iteration': step, 'optimizer_step': step}
        with (base/'trace'/f'dp_rank_{rank:05d}.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n');stream.flush()
        (base/f'ready-{rank}').touch()
        time.sleep(.4)


def heartbeat(path):
    with path.open('a', buffering=1) as stream:
        while True:
            stream.write('sample\n')
            time.sleep(.5)


def wait_until(predicate, processes, timeout, label):
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        if predicate():return
        for process in processes:
            if process.poll() is not None:
                raise RuntimeError(f'{label}: process exited {process.returncode}')
        time.sleep(.2)
    raise TimeoutError(label)


def rows(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def identity(process):
    stat=Path(f'/proc/{process.pid}/stat').read_text()
    return int(stat[stat.rfind(')')+2:].split()[19])


def stop(process):
    if process is None or process.poll() is not None:return
    process.terminate()
    try:process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill();process.wait(timeout=5)


def run_case(bundle, root, name, script):
    case=root/name;case.mkdir(mode=0o700)
    trace=case/'trace';trace.mkdir()
    # Production code intentionally requires 8 ranks. These are fixed test
    # fixtures only and cannot be interpreted as real GPU ranks.
    for rank in range(2,8):
        (trace/f'dp_rank_{rank:05d}.jsonl').write_text(json.dumps(
            {'rank':rank,'iteration':1,'optimizer_step':1})+'\n')
    fake=case/'nvidia-smi'
    fake.write_text('#!/usr/bin/python3\nimport signal,time\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\ntime.sleep(90)\n')
    fake.chmod(0o700)
    train_log=case/'train.log';events=case/'progress.jsonl'
    proc=[];files=[]
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='2,3',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        env.pop('PYTHONOPTIMIZE',None)
        train_output=train_log.open('x');files.append(train_output)
        job=subprocess.Popen([sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
                              '--nproc-per-node=2',str(script),'--rank',str(case)],
                             env=env,stdout=train_output,stderr=subprocess.STDOUT,start_new_session=True)
        proc.append(job)
        wait_until(lambda: all((case/f'ready-{r}').exists() for r in range(2)),[job],120,'NCCL rank start')
        dummy=subprocess.Popen([sys.executable,'-c','import time;time.sleep(300)'],start_new_session=True)
        proc.append(dummy)
        heartbeat_procs=[]
        for name2 in ('memory','gpu'):
            item=subprocess.Popen([sys.executable,str(script),'--heartbeat',str(case/f'{name2}.jsonl')],
                                  stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
            proc.append(item);heartbeat_procs.append(item)
        watch_env=dict(env,PATH=str(case)+':'+os.defpath)
        progress_source=bundle/'tools/experimental/diagnostic_supervision/progress_watch.py'
        log=(case/'progress.log').open('x');files.append(log)
        watcher=subprocess.Popen([sys.executable,str(progress_source),'--pid',str(job.pid),
            '--train-log',str(train_log),'--events',str(events),'--gpu-indices','2,3',
            '--trace-dir',str(trace),'--node','0','--interval-seconds','1',
            '--rank-progress-timeout-seconds','5','--timeout-seconds','1200'],
            env=watch_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        proc.append(watcher)
        wait_until(lambda:events.exists() and events.stat().st_size>0 and all((case/f'{x}.jsonl').exists() for x in ('memory','gpu')),
                   [job,dummy,watcher,*heartbeat_procs],20,'watchers start')
        source=bundle/'tools/experimental/diagnostic_supervision/local_supervisor.py'
        args=[]
        for watch_name,p in zip(('memory','gpu','progress'),(*heartbeat_procs,watcher)):
            args+=['--watch',f'{watch_name}:{p.pid}:{identity(p)}:{case / (watch_name+".jsonl")}']
        command=[sys.executable,str(source),*args,
                 '--target',f'launcher:{dummy.pid}:{identity(dummy)}',
                 '--target',f'torchrun:{job.pid}:{identity(job)}',
                 '--abort-file',str(case/'abort'),'--stop-file',str(case/'supervisor.stop'),
                 '--log',str(case/'supervisor.jsonl'),'--stale-seconds','30','--interval-seconds','1']
        guardlog=(case/'supervisor.stdout').open('x');files.append(guardlog)
        guard=subprocess.Popen(command,stdout=guardlog,stderr=subprocess.STDOUT,start_new_session=True)
        proc.append(guard)
        if name=='stall':
            before=[len(rows(trace/f'dp_rank_{r:05d}.jsonl')) for r in range(2)]
            # Two 10-second GPU query timeouts with the production 15-second
            # sampling period must occur while real rank steps continue.
            deadline=time.monotonic()+43
            while time.monotonic()<deadline:
                if any(p.poll() is not None for p in (job,dummy,watcher,guard,*heartbeat_procs)):
                    raise RuntimeError('training or observer exited during live progress')
                time.sleep(.5)
            after=[len(rows(trace/f'dp_rank_{r:05d}.jsonl')) for r in range(2)]
            ev=rows(events)
            if not all(a>b for a,b in zip(after,before)):
                raise RuntimeError('both real NCCL ranks must advance')
            gpu_timeouts=sum(any(e=='gpu: TimeoutExpired' for e in x.get('errors',[])) for x in ev)
            if gpu_timeouts<2:
                raise RuntimeError('two GPU query timeouts were not observed')
            if not any(any(e.get('kind')=='committed_rank_step' for e in x.get('evidence',[])) for x in ev):
                raise RuntimeError('real rank progress was not observed')
            (case/'stall').touch()
            rc=guard.wait(timeout=65)
            if rc==0:raise RuntimeError('true stall did not trip supervisor')
            if watcher.wait(timeout=10)!=1:raise RuntimeError('rank stall was not explicit failure')
            reason=rows(case/'supervisor.jsonl')[-1].get('reason')
            if reason!='progress exited or identity changed':raise RuntimeError('unexpected supervisor result')
            if not any((x.get('rank_progress') or {}).get('status')=='RANK_NO_PROGRESS' for x in rows(events)):
                raise RuntimeError('two-confirmation rank stall missing')
            job.wait(timeout=20);dummy.wait(timeout=20)
            return {'case':'stall','real_rank_steps_before':before,'real_rank_steps_after':after,
                    'gpu_query_timeouts':gpu_timeouts,'supervisor_reason':reason,'stall_detected':True}
        (case/'fatal').touch()
        rc=job.wait(timeout=45)
        if rc==0:raise RuntimeError('rank failure was not propagated')
        # Torchrun death is not success: supervisor merely permits caller to inspect rc.
        if guard.wait(timeout=15)!=0:raise RuntimeError('supervisor did not recognize target exit')
        if rows(case/'supervisor.jsonl')[-1].get('status')!='torchrun-exited':
            raise RuntimeError('target exit evidence missing')
        return {'case':'dead_rank','torchrun_exit_nonzero':True,'supervisor_status':'torchrun-exited'}
    finally:
        for p in reversed(proc):stop(p)
        for f in files:f.close()


def main():
    if len(sys.argv)==3 and sys.argv[1]=='--rank':return rank_main(Path(sys.argv[2]))
    if len(sys.argv)==3 and sys.argv[1]=='--heartbeat':return heartbeat(Path(sys.argv[2]))
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if not args.output.is_absolute() or not args.output.is_relative_to('/tmp') or args.output.exists():
        raise ValueError('new local output required')
    from progress_contract_locks import verify
    lockfds=[int(x) for x in os.environ.get('QWEN_FLASH_SUPERVISOR_LOCK_FDS','').split(',') if x]
    verify(Path('/tmp'),range(8),lockfds)
    source=args.bundle/'tools/experimental/diagnostic_supervision/progress_watch.py'
    text=source.read_text()
    if "parser.add_argument('--rank-progress-timeout-seconds', type=float, default=1200.)" not in text:
        raise RuntimeError('production rank timeout changed')
    supervisor=(args.bundle/'tools/experimental/diagnostic_supervision/local_supervisor.py').read_text()
    if "p.add_argument('--stale-seconds',type=float,default=30)" not in supervisor:
        raise RuntimeError('production supervisor stale timeout changed')
    args.output.mkdir(mode=0o700)
    cases=[run_case(args.bundle,args.output,'stall',Path(__file__).resolve()),
           run_case(args.bundle,args.output,'dead_rank',Path(__file__).resolve())]
    report={'status':'PASS','production_rank_timeout_seconds':1200,'contract_timeout_seconds':5,
            'synthetic_fixture_ranks':[2,3,4,5,6,7],'real_nccl_ranks':[0,1],
            'scope':'two-card NCCL functional contract; not model training or MFU','cases':cases}
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
