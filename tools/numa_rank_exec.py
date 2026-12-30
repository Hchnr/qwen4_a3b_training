#!/usr/bin/env python3
"""Opt-in per-rank physical-core partition, then exec the requested command.

The wrapper narrows the inherited CPU affinity; it never changes NUMA memory
policy or OpenMP environment. Capture one node-wide affinity mask before
torchrun and pass it unchanged as --expected-cpus to every local rank.
"""
import argparse
import ctypes
import json
import os
import platform
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def parse_cpu_list(value):
    cpus=set()
    if not value.strip(): raise ValueError('empty CPU list')
    for part in value.split(','):
        if not re.fullmatch(r'\d+(?:-\d+)?',part.strip()):
            raise ValueError(f'invalid CPU list component {part!r}')
        left,sep,right=part.strip().partition('-')
        first,last=int(left),int(right) if sep else int(left)
        if first>last: raise ValueError('reversed CPU range')
        cpus.update(range(first,last+1))
    return cpus


def cpu_list(cpus):
    return ','.join(str(cpu) for cpu in sorted(cpus))


def parse_gpu_inventory(text):
    result={}
    for line in text.splitlines():
        fields=[x.strip() for x in line.split(',')]
        if len(fields)!=2 or not fields[0].isdigit():
            raise ValueError('invalid nvidia-smi GPU inventory')
        index=int(fields[0]); match=re.fullmatch(r'([0-9a-fA-F]+):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])',fields[1])
        if not match or index in result: raise ValueError('invalid or duplicate GPU PCI address')
        domain,bus,device,func=(int(x,16) for x in match.groups())
        if domain>0xffff: raise ValueError('GPU PCI domain is outside sysfs range')
        result[index]=f'{domain:04x}:{bus:02x}:{device:02x}.{func:x}'
    if not result: raise ValueError('no GPUs found')
    return result


def visible_gpu_indices(inventory,visible):
    if visible is None: return sorted(inventory)
    parts=visible.split(',')
    if not parts or any(not x.strip().isdigit() for x in parts):
        raise ValueError('only explicit numeric CUDA_VISIBLE_DEVICES is supported')
    result=[int(x.strip()) for x in parts]
    if len(set(result))!=len(result) or any(x not in inventory for x in result):
        raise ValueError('CUDA_VISIBLE_DEVICES has duplicates or unknown GPU indices')
    return result


def read_topology(sysroot,allowed):
    """Return (package, core, NUMA node, allowed logical CPUs) records."""
    sysroot=Path(sysroot); records=defaultdict(set)
    for cpu in sorted(allowed):
        base=sysroot/'devices/system/cpu'/f'cpu{cpu}'/'topology'
        package=int((base/'physical_package_id').read_text().strip())
        core=int((base/'core_id').read_text().strip())
        nodes=list((sysroot/'devices/system/cpu'/f'cpu{cpu}').glob('node[0-9]*'))
        if len(nodes)!=1: raise ValueError(f'CPU {cpu} does not have exactly one NUMA node')
        node=int(nodes[0].name[4:])
        records[(package,core,node)].add(cpu)
    physical_nodes=defaultdict(set)
    for package,core,node in records: physical_nodes[(package,core)].add(node)
    if any(len(nodes)!=1 for nodes in physical_nodes.values()):
        raise ValueError('physical core spans multiple NUMA nodes')
    return [(p,c,n,tuple(sorted(cpus))) for (p,c,n),cpus in sorted(records.items())]


def allocate_rank(records,gpu_nodes,local_rank,cores_per_rank):
    if type(cores_per_rank) is not int or cores_per_rank<1:
        raise ValueError('cores per rank must be positive')
    if not 0<=local_rank<len(gpu_nodes): raise ValueError('local rank is outside visible GPUs')
    if any(type(node) is not int or node<0 for node in gpu_nodes):
        raise ValueError('every GPU must report a NUMA node')
    node=gpu_nodes[local_rank]
    peers=[i for i,value in enumerate(gpu_nodes) if value==node]
    candidates=[record for record in records if record[2]==node]
    if len(candidates)<len(peers)*cores_per_rank:
        raise ValueError(f'NUMA node {node} lacks enough allowed physical cores')
    offset=peers.index(local_rank)*cores_per_rank
    selected=candidates[offset:offset+cores_per_rank]
    # One allowed logical CPU per physical core avoids sibling overlap.
    cpus={record[3][0] for record in selected}
    if len(cpus)!=cores_per_rank: raise ValueError('physical core selection overlaps')
    return node,cpus,[(p,c) for p,c,_,_ in selected]


def mems_allowed():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('Mems_allowed_list:'):return line.split(':',1)[1].strip()
    raise ValueError('Mems_allowed_list unavailable')


def memory_policy():
    """Read Linux x86_64 thread policy; return unavailable instead of guessing."""
    if platform.machine()!='x86_64':
        return {'status':'unavailable','reason':'unsupported syscall architecture'}
    try:
        libc=ctypes.CDLL(None,use_errno=True)
        mode=ctypes.c_int(-1)
        words=(ctypes.c_ulong*16)()
        ctypes.set_errno(0)
        result=libc.syscall(239,ctypes.byref(mode),ctypes.byref(words),1024,None,0)
        if result!=0:
            code=ctypes.get_errno()
            return {'status':'unavailable','errno':code,'reason':os.strerror(code)}
        bits=ctypes.sizeof(ctypes.c_ulong)*8
        nodes=[i*bits+j for i,word in enumerate(words) for j in range(bits) if word&(1<<j)]
        return {'status':'available','mode':mode.value,'nodes':nodes}
    except (AttributeError,OSError,ValueError) as exc:
        return {'status':'unavailable','reason':f'{type(exc).__name__}: {exc}'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--capture-cpuset',action='store_true')
    parser.add_argument('--expected-cpus')
    parser.add_argument('--cores-per-rank',type=int,default=12)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    allowed=set(os.sched_getaffinity(0))
    if args.capture_cpuset:
        if args.command or args.expected_cpus: parser.error('capture-cpuset takes no command or expected mask')
        print(cpu_list(allowed));return 0
    if not args.expected_cpus or not args.command:
        parser.error('expected-cpus and a command after -- are required')
    if parse_cpu_list(args.expected_cpus)!=allowed:
        raise ValueError('inherited rank cpuset differs from the node-wide captured mask')
    command=args.command[1:] if args.command[0]=='--' else args.command
    if not command: parser.error('command after -- is empty')
    local_rank=int(os.environ['LOCAL_RANK'])
    local_world=int(os.environ['LOCAL_WORLD_SIZE'])
    output=subprocess.run(['nvidia-smi','--query-gpu=index,pci.bus_id','--format=csv,noheader,nounits'],
                          check=True,capture_output=True,text=True,timeout=15).stdout
    inventory=parse_gpu_inventory(output)
    visible=visible_gpu_indices(inventory,os.environ.get('CUDA_VISIBLE_DEVICES'))
    if len(visible)!=local_world:raise ValueError('visible GPU count differs from LOCAL_WORLD_SIZE')
    root=Path('/sys')
    gpu_nodes=[int((root/'bus/pci/devices'/inventory[index]/'numa_node').read_text().strip()) for index in visible]
    records=read_topology(root,allowed)
    node,selected,cores=allocate_rank(records,gpu_nodes,local_rank,args.cores_per_rank)
    before_mems=mems_allowed()
    before_policy=memory_policy()
    os.sched_setaffinity(0,selected)
    if set(os.sched_getaffinity(0))!=selected:raise RuntimeError('CPU affinity verification failed')
    after_mems=mems_allowed()
    if before_mems!=after_mems:raise RuntimeError('allowed NUMA memory nodes changed unexpectedly')
    after_policy=memory_policy()
    if (before_policy.get('status')=='available' and after_policy.get('status')=='available'
            and before_policy!=after_policy):
        raise RuntimeError('NUMA memory policy changed unexpectedly')
    print(json.dumps({'local_rank':local_rank,'gpu_index':visible[local_rank],'gpu_numa_node':node,
                      'cpus':sorted(selected),'physical_cores':cores,'mems_allowed_list':after_mems,
                      'memory_policy_before':before_policy,'memory_policy_after':after_policy,
                      'memory_policy_note':'inherited, not modified; actual allocation placement not verified',
                      'omp_num_threads':os.environ.get('OMP_NUM_THREADS')}),file=sys.stderr,flush=True)
    os.execvp(command[0],command)


if __name__=='__main__':raise SystemExit(main())
