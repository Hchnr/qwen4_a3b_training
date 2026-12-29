#!/usr/bin/env python3
"""Isolated GPU sampler; a blocked nvidia-smi never blocks the memory guard."""
import argparse
import json
import os
import time
from pathlib import Path
from node_monitor import query_gpu


class GPUHealth:
    def __init__(self,grace_seconds):
        self.grace_ns=int(grace_seconds*1e9);self.since=None

    def check(self,gpus,now):
        valid=(isinstance(gpus,list) and len(gpus)==8
               and all(isinstance(x,dict) and type(x.get('index')) is int
                       and type(x.get('memory_used_mib')) is int
                       and type(x.get('memory_total_mib')) is int
                       and type(x.get('utilization_percent')) is int
                       and isinstance(x.get('uuid'),str) and bool(x['uuid'])
                       and x['memory_total_mib']>0
                       and 0<=x['memory_used_mib']<=x['memory_total_mib']
                       and 0<=x['utilization_percent']<=100 for x in gpus)
               and {x['index'] for x in gpus}==set(range(8)))
        if valid:
            self.since=None
            return False
        if self.since is None:self.since=now
        return now-self.since>=self.grace_ns


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stop-file',type=Path,required=True)
    p.add_argument('--interval-seconds',type=float,default=2)
    p.add_argument('--error-grace-seconds',type=float,default=10)
    args=p.parse_args()
    if args.interval_seconds<=0 or args.error_grace_seconds<0: p.error('invalid interval or grace')
    if args.stop_file.exists(): p.error('stop file already exists')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    health=GPUHealth(args.error_grace_seconds)
    with args.output.open('x',buffering=1) as out:
        while True:
            now=time.monotonic_ns()
            gpus=query_gpu()
            failed=health.check(gpus,now)
            out.write(json.dumps({'wall_time_ns':time.time_ns(),'monotonic_ns':now,'gpus':gpus,
                                  'status':'failed' if failed else 'observing'})+'\n')
            if failed:return 1
            if args.stop_file.exists():return 0
            time.sleep(max(0,args.interval_seconds-(time.monotonic_ns()-now)/1e9))


if __name__=='__main__':raise SystemExit(main())
