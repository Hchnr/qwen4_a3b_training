#!/usr/bin/env python3
"""Read-only node-level sampler for a separately launched distributed job.

Sampling never synchronizes CUDA or communicates with training ranks. GPU
peaks are sampled observations; instantaneous peaks can be missed.
"""
import argparse
import json
import math
import os
import socket
import subprocess
import time
from pathlib import Path


CGROUP = Path('/sys/fs/cgroup')


def read_text(path):
    try:
        return path.read_text().strip()
    except OSError as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}


def read_scalar(name):
    value=read_text(CGROUP/name)
    if isinstance(value,dict) or value == 'max': return value
    try: return int(value)
    except ValueError: return {'error':f'invalid scalar: {value!r}'}


def read_key_values(name):
    value=read_text(CGROUP/name)
    if isinstance(value,dict): return value
    result={}
    try:
        for line in value.splitlines():
            key, number = line.split()
            result[key]=int(number)
    except (ValueError,TypeError) as exc:
        return {'error':f'invalid key-value file {name}: {exc}'}
    return result


def read_pressure(name):
    value=read_text(CGROUP/name)
    if isinstance(value,dict): return value
    result={}
    try:
        for line in value.splitlines():
            category,*parts=line.split()
            result[category]={k:(int(v) if k=='total' else float(v))
                              for k,v in (part.split('=',1) for part in parts)}
    except (ValueError,TypeError) as exc:
        return {'error':f'invalid pressure file {name}: {exc}'}
    return result


def host_mem_available():
    value=read_text(Path('/proc/meminfo'))
    if isinstance(value,dict): return value
    try:
        for line in value.splitlines():
            fields=line.split()
            if fields and fields[0]=='MemAvailable:':
                if len(fields)!=3 or fields[2]!='kB': raise ValueError('unexpected MemAvailable units')
                result=int(fields[1])*1024
                if result<0: raise ValueError('negative MemAvailable')
                return result
        raise ValueError('MemAvailable missing')
    except (ValueError,TypeError) as exc:
        return {'error':f'invalid /proc/meminfo: {exc}'}


def query_gpu():
    args=['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
          '--format=csv,noheader,nounits']
    try:
        proc=subprocess.run(args,check=True,capture_output=True,text=True,timeout=5)
        result=[]
        for line in proc.stdout.splitlines():
            index,uuid,used,total,util=(x.strip() for x in line.split(','))
            result.append(dict(index=int(index),uuid=uuid,memory_used_mib=int(used),
                               memory_total_mib=int(total),utilization_percent=int(util)))
        return result
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        return {'error':f'{type(exc).__name__}: {exc}'}


def sample(node,checkpoint_parent=None,*,skip_gpu_query=False):
    start=time.monotonic_ns()
    result=dict(node=node,hostname=socket.gethostname(),wall_time_ns=time.time_ns(),
                monotonic_ns=start,cgroup_memory_current_bytes=read_scalar('memory.current'),
                cgroup_memory_max_bytes=read_scalar('memory.max'),
                cgroup_memory_peak_bytes=read_scalar('memory.peak'),
                cgroup_memory_events=read_key_values('memory.events'),
                cgroup_memory_stat=read_key_values('memory.stat'),
                cgroup_memory_pressure=read_pressure('memory.pressure'),
                host_mem_available_bytes=host_mem_available(),
                cgroup_io_pressure=read_pressure('io.pressure'),
                cgroup_cpu_pressure=read_pressure('cpu.pressure'),
                gpus={'disabled':'separate GPU observer required'} if skip_gpu_query else query_gpu())
    if checkpoint_parent:
        try:
            fs=os.statvfs(checkpoint_parent)
            result['checkpoint_free_bytes']=fs.f_bavail*fs.f_frsize
        except OSError as exc:
            result['checkpoint_free_bytes']={'error':f'{type(exc).__name__}: {exc}'}
    result['sample_duration_ns']=time.monotonic_ns()-start
    return result


class Watchdog:
    """Produce a node-local abort record; external launcher stops only its job."""
    def __init__(self,args):
        self.args=args;self.initial_events=None;self.since={}

    def check(self,s):
        args=self.args;now=s['monotonic_ns']; events=s['cgroup_memory_events']; stat=s['cgroup_memory_stat']
        errors=[];reasons=[]
        if not isinstance(events,dict) or 'error' in events or any(k not in events for k in ('oom','oom_kill')):
            errors.append('memory.events unavailable')
        elif self.initial_events is None:self.initial_events={k:events[k] for k in ('oom','oom_kill')}
        elif any(events[k]>self.initial_events[k] for k in self.initial_events):reasons.append('cgroup OOM counter increased')
        current=s['cgroup_memory_current_bytes']
        maximum=s.get('cgroup_memory_max_bytes')
        required=('inactive_file','anon','shmem','slab_unreclaimable')
        if (type(current) is not int or current < 0 or type(maximum) is not int or maximum <= 0
                or not isinstance(stat,dict)
                or any(type(stat.get(k)) is not int or stat[k] < 0 for k in required)):
            errors.append('cgroup memory current/max/categories unavailable')
        else:
            # This is conservative cache-adjusted usage, not measured unreclaimable memory.
            working=max(0,current-stat['inactive_file'])
            s['cache_adjusted_memory_bytes']=working
            # cgroup v2 shmem is included in file, not anon; never add total file here.
            # This sum is a diagnostic approximation, not a measured pinned/unreclaimable total.
            anon_shmem_slab=stat['anon']+stat['shmem']+stat['slab_unreclaimable']
            s['anon_shmem_slab_bytes']=anon_shmem_slab
            s['cgroup_memory_fraction']=current/maximum
            critical=(current/maximum>=args.min_cgroup_fraction
                      and anon_shmem_slab>=args.working_set_limit_bytes)
            if self.sustained('memory_limit',critical,now,args.memory_limit_sustain_seconds):
                reasons.append('cgroup near limit and anon/shmem/unreclaimable slab exceeded threshold')
        # Storage waits can cause memory PSI without a capacity problem. Preserve
        # PSI; abort when it persists alongside a measurable headroom risk.
        p=s.get('cgroup_memory_pressure')
        available=s.get('host_mem_available_bytes')
        if type(available) is not int or available<0:
            errors.append('host MemAvailable unavailable')
        full=p.get('full') if isinstance(p,dict) else None
        avg10=full.get('avg10') if isinstance(full,dict) else None
        if type(avg10) not in (float,int) or not math.isfinite(avg10) or not 0<=avg10<=100:
            errors.append('cgroup_memory_pressure unavailable')
        elif ('cgroup_memory_fraction' in s and 'anon_shmem_slab_bytes' in s
              and type(available) is int and available>=0):
            risk=(s['cgroup_memory_fraction']>=args.min_cgroup_fraction
                  or s['anon_shmem_slab_bytes']>=args.psi_anon_shmem_slab_limit_bytes
                  or available<args.min_host_mem_available_bytes)
            s['memory_psi_headroom_risk']=risk
            if self.sustained('memory_psi',avg10>=args.max_memory_full_psi_avg10 and risk,
                              now,args.memory_psi_sustain_seconds):
                reasons.append('cgroup memory PSI sustained high with memory headroom risk')
        if not args.no_checkpoint:
            free=s.get('checkpoint_free_bytes')
            if type(free) is not int:errors.append('checkpoint free space unavailable')
            elif free<args.min_live_free_bytes:reasons.append('checkpoint free space below live threshold')
        if not args.skip_gpu_query and (not isinstance(s.get('gpus'),list) or len(s['gpus'])!=8):
            errors.append('GPU sample unavailable')
        if self.sustained('sampling_errors',bool(errors),now,args.sample_error_sustain_seconds):
            reasons.append('required resource sampling unavailable: '+', '.join(errors))
        return reasons

    def sustained(self,key,active,now,seconds):
        if not active:self.since.pop(key,None);return False
        if key not in self.since:self.since[key]=now
        return now-self.since[key]>=seconds*1e9


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--node',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stop-file',type=Path,required=True)
    p.add_argument('--interval-seconds',type=float,default=1.0)
    p.add_argument('--checkpoint-parent',type=Path)
    p.add_argument('--abort-file',type=Path)
    p.add_argument('--no-checkpoint',action='store_true',
                   help='skip shared checkpoint storage sampling for explicitly no-save diagnostics')
    p.add_argument('--skip-gpu-query',action='store_true',
                   help='use a separate GPU observer so nvidia-smi cannot stall this guard')
    p.add_argument('--local-only',action='store_true',
                   help='require all guard paths to share a resolved directory under /tmp')
    p.add_argument('--working-set-limit-bytes',type=int,default=1_750_000_000_000)
    p.add_argument('--min-cgroup-fraction',type=float,default=0.95)
    p.add_argument('--memory-limit-sustain-seconds',type=float,default=30)
    p.add_argument('--max-memory-full-psi-avg10',type=float,default=10.0)
    p.add_argument('--memory-psi-sustain-seconds',type=float,default=60)
    p.add_argument('--psi-anon-shmem-slab-limit-bytes',type=int,default=1_500_000_000_000)
    p.add_argument('--min-host-mem-available-bytes',type=int,default=64_000_000_000)
    p.add_argument('--min-live-free-bytes',type=int,default=1_000_000_000_000)
    p.add_argument('--sample-error-sustain-seconds',type=float,default=10)
    args=p.parse_args()
    if args.interval_seconds <= 0: p.error('interval-seconds must be positive')
    if not 0 < args.min_cgroup_fraction <= 1: p.error('min-cgroup-fraction must be in (0, 1]')
    if args.no_checkpoint and args.checkpoint_parent: p.error('no-checkpoint forbids checkpoint-parent')
    if args.abort_file and not (args.no_checkpoint or args.checkpoint_parent): p.error('guard requires checkpoint-parent or no-checkpoint')
    if args.checkpoint_parent and not args.abort_file: p.error('checkpoint-parent requires abort-file')
    if args.skip_gpu_query and not args.no_checkpoint: p.error('skip-gpu-query is restricted to no-checkpoint diagnostics')
    if args.local_only:
        if not args.no_checkpoint or not args.abort_file: p.error('local-only requires no-checkpoint and abort-file')
        parent=args.output.parent.resolve(strict=True)
        if not parent.is_relative_to(Path('/tmp').resolve()) or any(
                path.parent.resolve(strict=True)!=parent for path in (args.stop_file,args.abort_file)):
            p.error('local-only guard paths must share a directory under /tmp')
    if args.abort_file and args.abort_file.exists():p.error('abort file already exists')
    if args.stop_file.exists(): p.error('stop file already exists; use a fresh run directory')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive creation avoids silently combining runs or overwriting evidence.
    watchdog=Watchdog(args) if args.abort_file else None
    with args.output.open('x',buffering=1) as out:
        while True:
            record=sample(args.node,args.checkpoint_parent,skip_gpu_query=args.skip_gpu_query)
            reasons=watchdog.check(record) if watchdog else []
            out.write(json.dumps(record,separators=(',',':'))+'\n')
            if reasons:
                # O_EXCL prevents overwriting a previous incident; launcher polls this file.
                with args.abort_file.open('x') as incident:
                    json.dump({'node':args.node,'wall_time_ns':record['wall_time_ns'],
                               'reasons':reasons,'sample':record},incident,indent=2)
                    incident.write('\n');incident.flush();os.fsync(incident.fileno())
                break
            if args.stop_file.exists(): break
            time.sleep(max(0,args.interval_seconds-record['sample_duration_ns']/1e9))


if __name__=='__main__': main()
