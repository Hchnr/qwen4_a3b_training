"""Guarded node-local CPU certificate match; only safe outcomes are reported."""
import json
import math
import os
from pathlib import Path
import resource
import select
import signal
import subprocess
import tempfile
import time

import psutil

_ACTIVE_CHILD = None
PROBE_NAME = 'flash_next_stage4_certificate_match_probe.py'

if __package__:
    from .flash_next_stage4_fresh_node_supervisor import (SafeProgress, _enable_subreaper, _drain_owned_children,
        _terminate, process_tree_usage, resource_fault)
    from .flash_next_stage4_match_locks import acquire_locks, release_locks
else:
    from flash_next_stage4_fresh_node_supervisor import (SafeProgress, _enable_subreaper, _drain_owned_children,
        _terminate, process_tree_usage, resource_fault)
    from flash_next_stage4_match_locks import acquire_locks, release_locks


class MatchProgress(SafeProgress):
    def feed(self, value, now):
        if type(value) is not dict or value.get('event') not in ('match_started','match_done','result'):
            return super().feed(value, now)
        stamp = value.get('stamp_ns')
        if type(stamp) is not int or stamp < 1 or stamp / 1e9 > now + 1 or stamp / 1e9 < self.started:
            raise ValueError('invalid event time')
        event_time = stamp / 1e9
        if self.expired(event_time): raise ValueError('stage limit exceeded')
        event = value['event']
        if event == 'match_started' and set(value) == {'event','stamp_ns'} and self.phase == 'source_done' and self.completed == 8:
            self.phase = 'match'
        elif event == 'match_done' and set(value) == {'event','stamp_ns'} and self.phase == 'match':
            self.phase = 'match_done'
        elif event == 'result' and set(value) == {'event','stamp_ns','result'}:
            result = value['result']
            if (type(result) is not dict or set(result) != {'match','independent_certificate_valid'}
                    or result.get('match') not in ('matched','not_matched','unknown')
                    or type(result.get('independent_certificate_valid')) is not bool
                    or (result['match'] != 'unknown' and
                        (self.phase != 'match_done' or self.completed != 8 or not result['independent_certificate_valid']))):
                raise ValueError('invalid result')
            self.result, self.phase = result, 'result'
        else:
            raise ValueError('out-of-order event')
        self.started = event_time

    def expired(self, now):
        if self.phase in ('match','match_done'):
            return now - self.started > 60
        return super().expired(now)


def _pressure(path):
    line = next(line for line in Path(path).read_text().splitlines() if line.startswith('full '))
    values = dict(item.split('=',1) for item in line.split()[1:])
    result = float(values['avg10']), float(values['avg60'])
    if not all(math.isfinite(value) and value >= 0 for value in result):
        raise ValueError('invalid pressure')
    return result


def _local_admission():
    root = Path('/sys/fs/cgroup')
    current, limit = int((root/'memory.current').read_text()), int((root/'memory.max').read_text())
    mem10, mem60 = _pressure(root/'memory.pressure')
    io10, io60 = _pressure(root/'io.pressure')
    if (limit-current < 16 << 30 or max(mem10,mem60) > 1.0 or max(io10,io60) > 10.0):
        raise RuntimeError('local resource admission rejected')
    gpu = subprocess.run(['timeout','5','nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],
                         capture_output=True,text=True)
    apps = subprocess.run(['timeout','5','nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                          capture_output=True,text=True)
    if (gpu.returncode or apps.returncode or len(gpu.stdout.splitlines()) != 8
            or any(line.strip() != '0' for line in gpu.stdout.splitlines()) or apps.stdout.strip()):
        raise RuntimeError('GPU admission rejected')


def main():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    def interrupted(signum, frame):
        raise RuntimeError('supervisor interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    held = acquire_locks()
    try:
        _local_admission()
        return _run_held()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if _ACTIVE_CHILD is not None:
            if _ACTIVE_CHILD.poll() is None:
                _terminate(_ACTIVE_CHILD)
            empty, _, _ = _drain_owned_children()
            while not empty:
                time.sleep(1)
                empty, _, _ = _drain_owned_children()
        release_locks(held)


def _run_held():
    global _ACTIVE_CHILD
    root = Path(__file__).resolve().parents[1]
    python = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
    work = Path(tempfile.mkdtemp(prefix='flash-ga3-match-', dir='/tmp')); os.chmod(work,0o700)
    for name in ('tmp','hf','xdg'): (work/name).mkdir(mode=0o700)
    read_fd, write_fd = os.pipe(); os.set_blocking(read_fd,False)
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
        'NUMEXPR_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1',
        'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TMPDIR':str(work/'tmp'),'HF_HOME':str(work/'hf'),
        'XDG_CACHE_HOME':str(work/'xdg'),'TORCHINDUCTOR_CACHE_DIR':str(work/'tmp'),
        'TRITON_CACHE_DIR':str(work/'tmp'),'HF_HUB_DISABLE_TELEMETRY':'1',
        'PYTHONPATH':str(root)+':'+str(root/'src')+':/tmp/qwen4-kickoff-megatron',
        'FRESH_MATCH_RESULT_FD':str(write_fd)})
    def limits():
        resource.setrlimit(resource.RLIMIT_AS,(48 << 30,48 << 30));os.umask(0o077)
    started=time.monotonic();_enable_subreaper()
    child=subprocess.Popen([python,str(root/'tools'/PROBE_NAME)],
        cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        start_new_session=True,pass_fds=(write_fd,),preexec_fn=limits)
    _ACTIVE_CHILD = child
    os.close(write_fd)
    print(json.dumps({'status':'RUNNING','local_directory':str(work),'locks':57}),flush=True)
    progress=MatchProgress(started);buf=b'';reason=None;max_rss=max_read=0;io_bad_since=None;mem_bad_since=None
    while True:
        try:
            ready,_,_=select.select([read_fd],[],[],0.5)
            if ready:
                buf+=os.read(read_fd,65536)
                if len(buf)>65536:raise ValueError('event size')
                while b'\n' in buf:
                    line,buf=buf.split(b'\n',1);progress.feed(json.loads(line),time.monotonic())
        except Exception:
            reason='invalid_event'
        if child.poll() is not None:
            if time.monotonic()-started>1200:reason='total_time_limit'
            break
        try:
            proc=psutil.Process(child.pid);rss,read=process_tree_usage([proc,*proc.children(recursive=True)])
            max_rss,max_read=max(max_rss,rss),max(max_read,read)
            fault=resource_fault(rss,read,time.monotonic()-started,progress,time.monotonic())
            if fault:reason=fault
            now=time.monotonic();io10,_=_pressure('/sys/fs/cgroup/io.pressure');mem10,_=_pressure('/sys/fs/cgroup/memory.pressure')
            io_bad_since=(io_bad_since or now) if io10>25 else None
            mem_bad_since=(mem_bad_since or now) if mem10>1 else None
            if io_bad_since is not None and now-io_bad_since>=30:reason='sustained_io_pressure'
            if mem_bad_since is not None and now-mem_bad_since>=10:reason='sustained_memory_pressure'
        except (psutil.NoSuchProcess,ProcessLookupError):
            pass
        except Exception:
            reason='resource_monitor_failed'
        if reason:
            if not _terminate(child):reason='child_uninterruptible'
            break
    os.close(read_fd)
    empty,signalled,reaped=_drain_owned_children()
    while not empty:
        # Locks remain held while any adopted descendant is unreaped.
        time.sleep(1);empty,more_signalled,more_reaped=_drain_owned_children()
        signalled+=more_signalled;reaped+=more_reaped
    if signalled or reaped:reason=reason or 'unexpected_descendant'
    result = progress.result if reason is None and (child.returncode == 0 or
        (child.returncode == 1 and progress.result and progress.result['match'] == 'unknown')) else None
    if result is None:result={'match':'unknown','independent_certificate_valid':False}
    report={'match':result['match'],'independent_certificate_valid':result['independent_certificate_valid'],
        'reason':reason,'exit_code':child.poll(),'completed_source_ranks':progress.completed,
        'elapsed_seconds':round(time.monotonic()-started,2),'peak_process_tree_rss_bytes':max_rss,
        'max_process_tree_physical_read_bytes':max_read,
        'cleanup':{'tree_empty_echild':empty,'adopted_signalled':signalled,'adopted_reaped':reaped}}
    fd=os.open(work/'status.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:json.dump(report,stream,sort_keys=True);stream.write('\n')
    print(json.dumps({'match':report['match'],'independent_certificate_valid':report['independent_certificate_valid'],
        'local_status':str(work/'status.json'),'cleanup':report['cleanup']}),flush=True)
    return 0 if result['match'] in ('matched','not_matched') else 1


if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception: print(json.dumps({'match':'unknown','independent_certificate_valid':False}),flush=True);raise SystemExit(1)
