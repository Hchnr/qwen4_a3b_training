#!/usr/bin/env python3
"""Coordinate one guarded synthetic WORLD16 probe phase on both nodes.

READY requires each node to hold all locks and pass resource/source checks.
Only after both READY files match the fresh session is GO written. A node
failure, coordinator interruption or missing heartbeat aborts both sides.
This does not perform the required semantic gradient/state comparison.
"""
import argparse
import json
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import time

PYTHON='/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'


class Node:
    def __init__(self,host,index,bundle,phase,session,state):
        self.host,self.index,self.bundle,self.phase,self.session,self.state=host,index,bundle,phase,session,state
        self.phase_dir=f'{bundle}/node{index}_{phase}';self.process=None;self.log=None

    def ssh(self,argv,timeout=10):
        return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',self.host,shlex.join(argv)],
                              capture_output=True,text=True,timeout=timeout)

    def read(self,path):
        code='import pathlib,sys; p=pathlib.Path(sys.argv[1]); print(p.read_text(),end="") if p.is_file() else sys.exit(3)'
        r=self.ssh([PYTHON,'-c',code,path])
        return r.stdout if r.returncode==0 else None

    def marker(self,name,contents,*,replace=False):
        code=('import os,sys; p=sys.argv[1]; data=sys.argv[2].encode(); '
              't=p+".tmp."+str(os.getpid()); '
              'f=os.open(t,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600); '
              'os.write(f,data); os.fsync(f); os.close(f); '+
              ('os.replace(t,p)' if replace else 'os.link(t,p); os.unlink(t)'))
        r=self.ssh([PYTHON,'-c',code,f'{self.phase_dir}/{name}',contents])
        if r.returncode:raise RuntimeError(f'node {self.index} marker {name} failed: {r.stderr.strip()}')

    def start(self,proof,address,port):
        assignments={
            'FLASH_WORLD16_BUNDLE':self.bundle,'FLASH_WORLD16_PROOF_SHA256':proof,
            'FLASH_WORLD16_PHASE':self.phase,'FLASH_WORLD16_NODE_RANK':str(self.index),
            'FLASH_WORLD16_MASTER_ADDR':address,'FLASH_WORLD16_MASTER_PORT':str(port),
            'FLASH_WORLD16_SESSION':self.session,
        }
        cmd=['env',*(f'{k}={v}' for k,v in assignments.items()),
             'bash',f'{self.bundle}/run_flash_next_expert_world16_node.sh']
        self.log=(self.state/f'node{self.index}.log').open('x')
        self.process=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',self.host,shlex.join(cmd)],
                                      stdout=self.log,stderr=subprocess.STDOUT)

    def close(self):
        if self.log:self.log.close()


def coordinate(nodes,session,proof,address,port,*,startup=120,runtime=1200,peer_grace=45,allow_cpu_test=False):
    incidents=[];interrupted=[];old={}
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        old[sig]=signal.signal(sig,lambda signum,frame:interrupted.append(signum))
    launched=[];started=False;counter=0;next_beat=0
    def abort():
        for node in launched:
            try:node.marker('ABORT',session+'\n')
            except Exception as e:incidents.append(f'node {node.index} abort notification: {e}')
    try:
        if nodes[0].phase=='placed':
            for node in nodes:
                raw=node.read(f'{node.bundle}/node{node.index}_baseline/guard-result.json')
                result=json.loads(raw) if raw else {}
                if (result.get('success') is not True or result.get('cpu_test') is not False
                        or result.get('proof_sha256')!=proof or result.get('node')!=node.index
                        or result.get('phase')!='baseline' or result.get('trainer_exit_codes')!=[0]):
                    raise RuntimeError(f'node {node.index} baseline not verified')
        for node in nodes:
            node.start(proof,address,port);launched.append(node)
        deadline=time.monotonic()+startup
        while True:
            if interrupted:raise RuntimeError(f'coordinator interrupted {interrupted}')
            if any(node.process.poll() is not None for node in nodes):raise RuntimeError('node exited before READY')
            if all(node.read(f'{node.phase_dir}/READY')==session+'\n' for node in nodes):break
            if time.monotonic()>deadline:raise RuntimeError('READY timeout')
            time.sleep(.5)
        for node in nodes:node.marker('HEARTBEAT',session+':0\n',replace=True)
        for node in nodes:node.marker('GO',session+'\n')
        started=True;deadline=time.monotonic()+runtime;next_beat=time.monotonic()+5;first_exit=None
        while True:
            if interrupted:raise RuntimeError(f'coordinator interrupted {interrupted}')
            status=[node.process.poll() for node in nodes]
            if any(code is not None and code!=0 for code in status):raise RuntimeError(f'node failure {status}')
            if all(code==0 for code in status):break
            if any(code==0 for code in status):
                if first_exit is None:first_exit=time.monotonic()
                if time.monotonic()-first_exit>peer_grace:raise RuntimeError('peer exit timeout')
            if time.monotonic()>deadline:raise RuntimeError('phase timeout')
            if time.monotonic()>=next_beat:
                counter+=1
                for node,code in zip(nodes,status,strict=True):
                    if code is None:node.marker('HEARTBEAT',session+f':{counter}\n',replace=True)
                next_beat=time.monotonic()+5
            time.sleep(.2)
    except Exception as e:
        incidents.append(f'{type(e).__name__}: {e}');abort()
    finally:
        for node in launched:
            try:node.process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                incidents.append(f'node {node.index} ssh did not exit; remote cleanup unverified')
                node.process.terminate()
                try:node.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    node.process.kill();node.process.wait()
            node.close()
        for sig,handler in old.items():signal.signal(sig,handler)
    results=[]
    for node in nodes:
        try:
            raw=node.read(f'{node.phase_dir}/guard-result.json');result=json.loads(raw) if raw else None
        except Exception as e:incidents.append(f'node {node.index} result unavailable: {e}');result=None
        results.append(result)
        rescue=result.get('rescue') if result else None
        if (not result or result.get('success') is not True or result.get('session')!=session
                or result.get('node')!=node.index or result.get('phase')!=node.phase
                or result.get('proof_sha256')!=proof or result.get('trainer_exit_codes')!=[0]
                or (result.get('cpu_test') is not False and not allow_cpu_test)
                or not isinstance(rescue,dict) or rescue.get('tree_empty_echild') is not True
                or rescue.get('observer_alive_before_stop') is not True
                or rescue.get('errors') or rescue.get('rescued')):
            incidents.append(f'node {node.index} guard did not prove successful exit')
    success=(started and not incidents and len(launched)==2 and all(n.process.returncode==0 for n in nodes))
    return {'success':bool(success),'phase':nodes[0].phase,'session':session,
            'node_ssh_exits':[n.process.returncode if n.process is not None else None for n in nodes],
            'node_results':results,'incidents':incidents,
            'scope':'synthetic phase exits only; compare numeric outputs separately'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--master-host',required=True);p.add_argument('--worker-host',required=True)
    p.add_argument('--bundle',required=True);p.add_argument('--proof-sha256',required=True)
    p.add_argument('--phase',choices=('baseline','placed'),required=True);p.add_argument('--master-addr',required=True)
    p.add_argument('--port',type=int,required=True);p.add_argument('--state',type=Path,required=True)
    a=p.parse_args()
    for host in (a.master_host,a.worker_host):
        if not re.fullmatch('[A-Za-z0-9_.@:-]+',host):raise ValueError('invalid host')
    if a.master_host==a.worker_host:raise ValueError('distinct nodes required')
    if not re.fullmatch('/tmp/[A-Za-z0-9_./-]+',a.bundle) or '..' in a.bundle:raise ValueError('invalid bundle')
    if not re.fullmatch('[a-f0-9]{64}',a.proof_sha256):raise ValueError('invalid proof')
    if not re.fullmatch('[A-Za-z0-9.:-]+',a.master_addr) or not 1024<=a.port<=65535:raise ValueError('invalid address or port')
    state=a.state.resolve();
    if not state.is_relative_to(Path('/tmp')):raise ValueError('controller state must be in /tmp')
    state.mkdir(mode=0o700,parents=False,exist_ok=False)
    session=secrets.token_hex(16)
    nodes=[Node(a.master_host,0,a.bundle,a.phase,session,state),Node(a.worker_host,1,a.bundle,a.phase,session,state)]
    result=coordinate(nodes,session,a.proof_sha256,a.master_addr,a.port)
    (state/'pair-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'success':result['success'],'session':session,'incidents':result['incidents']}))
    return 0 if result['success'] else 1


if __name__=='__main__':raise SystemExit(main())
