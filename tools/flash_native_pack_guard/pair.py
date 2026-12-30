"""Run gated A/A, then A/B, on an isolated two-GPU tiny bundle.

Do not use for throughput. The child guard owns locks and rank cleanup. If this
controller dies, the guard notices its PID/starttime and stops only its own
ranks. A phase failure or incomplete independent audit never starts the next.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import audit_phase
import outer_reaper
import verify_sources


def write_result(root,result):
    temp=root/'pair-result.tmp'
    with temp.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temp,root/'pair-result.json')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--manifest-sha256',required=True)
    parser.add_argument('--base-port',type=int,required=True)
    parser.add_argument('--recompute',choices=('0','1'),required=True)
    parser.add_argument('--prefetch',choices=('0','default'),required=True)
    parser.add_argument('--node',type=int,choices=(0,1),required=True)
    parser.add_argument('--rng-scope',choices=('0','1'),default='0')
    parser.add_argument('--aa-only',action='store_true',help='diagnose A/A only; never launch A/B')
    args=parser.parse_args()
    if (not args.out.is_absolute() or not args.out.is_relative_to('/tmp') or args.out.exists()
            or args.out.resolve(strict=False)!=args.out
            or re.fullmatch('[0-9a-f]{64}',args.manifest_sha256) is None
            or not 1024<=args.base_port<65535):
        raise ValueError('fresh /tmp output, pinned manifest and two valid ports required')
    root=args.out;root.mkdir(mode=0o700)
    result={'status':'INCOMPLETE','phase':'initializing','manifest_sha256':args.manifest_sha256,
            'recompute':args.recompute,'prefetch':args.prefetch,'rng_scope':args.rng_scope,'events':[]}
    child=None;received=[]
    old={sig:signal.signal(sig,lambda signum,frame:received.append(signum))
         for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP)}
    try:
        bundle=Path(__file__).resolve().parent.parent
        verify_sources.verify_bundle(bundle,args.manifest_sha256)
        own=outer_reaper.stat(os.getpid())
        if not own or own['state']=='Z':raise RuntimeError('controller identity unavailable')
        validated=[]
        for index,mode in enumerate(('baseline_aa',) if args.aa_only else ('baseline_aa','ab')):
            if received:raise RuntimeError('controller interrupted before phase')
            phase=root/('aa' if mode=='baseline_aa' else 'ab');phase.mkdir(mode=0o700)
            cmd=[sys.executable,str(bundle/'guard/dual_guard.py'),'--script',str(bundle/'probe.py'),
                 '--out',str(phase),'--port',str(args.base_port+index),'--manifest-sha256',args.manifest_sha256,
                 '--mode',mode,'--recompute',args.recompute,'--prefetch',args.prefetch,'--node',str(args.node),
                 '--rng-scope',args.rng_scope,
                 '--timeout','1200','--controller-pid',str(os.getpid()),'--controller-start',str(own['start'])]
            if mode=='ab':cmd.extend(('--aa-output',str(root/'aa')))
            result['phase']=mode
            with (root/(mode+'.guard.log')).open('x') as log:
                child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                sent=False
                while child.poll() is None:
                    if received and not sent:
                        child.send_signal(signal.SIGTERM);sent=True
                    time.sleep(.1)
                code=child.returncode;child=None
            result['events'].append({'phase':mode,'guard_exit':code})
            if received:raise RuntimeError('controller interrupted')
            if code!=0:raise RuntimeError(f'{mode} guard failed')
            validated.append(audit_phase.audit(phase,mode=mode,manifest=args.manifest_sha256,
                                               recompute=args.recompute,prefetch=args.prefetch,rng_scope=args.rng_scope))
        if args.aa_only:
            result.update(status='AA_PASS',phase='complete',scope='WORLD2 synthetic tiny A/A only, no MFU')
        else:
            audit_phase.compare(*validated)
            result.update(status='PASS',phase='complete',scope='WORLD2 synthetic tiny, no MFU')
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            while child.poll() is None:time.sleep(.1)
        write_result(root,result)
        for sig,handler in old.items():signal.signal(sig,handler)
    return 0 if result['status'] in ('PASS','AA_PASS') else 1


if __name__=='__main__':raise SystemExit(main())
