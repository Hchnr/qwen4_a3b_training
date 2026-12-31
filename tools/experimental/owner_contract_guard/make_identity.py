"""Build one node's private synthetic contract identity; never start GPUs.

Run separately on both nodes after the current benchmark releases resources.
Hashing installed packages and Megatron sources may generate substantial I/O.
The resulting identity files must agree exactly before the guarded launch.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from tools.experimental.owner_contract_guard import node_guard as guard


def prepare(args):
    root = Path(args.root).resolve(strict=True)
    config = Path(args.config).resolve(strict=True)
    python = Path(args.python).absolute()
    megatron = Path(args.megatron_root).resolve(strict=True)
    ptxas = Path(args.ptxas).resolve(strict=True)
    cc = Path(args.cc).resolve(strict=True)
    cuda_include = Path(args.cuda_include).resolve(strict=True)
    if (not root.is_relative_to('/tmp') or not config.is_relative_to(root)
            or not megatron.is_relative_to('/tmp') or not args.output.is_absolute()
            or not args.output.parent.resolve(strict=True).is_relative_to('/tmp')):
        raise ValueError('private local root, config and output required')
    output = subprocess.check_output([str(ptxas), '--version'], text=True, stderr=subprocess.STDOUT,
                                     timeout=15, env={'PATH':'/usr/bin:/bin','LC_ALL':'C'})
    versions = re.findall(r'\bV[0-9]+\.[0-9]+\.[0-9]+\b', output)
    if len(versions) != 1:
        raise ValueError('unrecognized ptxas version')
    identity = {'version':'owner-mfsdp-ep8-v1', 'session':args.session, 'arm':'AABB',
        'source_sha256':guard.tree_hash(root, guard.SOURCE_FILES, guard.SOURCE_TREES),
        'config_sha256':guard.file_hash(config), 'python_sha256':guard.file_hash(python),
        'megatron_sha256':guard.tree_hash(megatron, (), ('megatron',)),
        'runtime_sha256':'0'*64, 'mapping_sha256':guard.mapping_hash('AABB'),
        'ptxas_path':str(ptxas), 'ptxas_sha256':guard.file_hash(ptxas), 'ptxas_version':versions[0],
        'cuda_include_path':str(cuda_include), 'cuda_headers_sha256':guard.compute_cuda_headers_digest(cuda_include, cc),
        'cc_path':str(cc), 'cc_sha256':guard.file_hash(cc), 'master_addr':args.master_addr,
        'master_port':args.master_port, 'control_port':args.control_port, 'world_size':16,
        'local_world_size':8, 'no_checkpoint':True, 'synthetic_only':True, 'timeout_seconds':args.timeout_seconds}
    env=guard.make_worker_env(os.environ,identity=identity,node=args.node,devices=list(range(8)),
                              root=root,config=config,megatron_root=megatron)
    runtime=guard.validate_runtime_origins(python,None,env)
    identity['runtime_sha256']=runtime['runtime_sha256']
    guard.check_identity(identity)
    guard.source_preflight(identity,root,config,python,megatron,None)
    guard.validate_driver_compile(identity,runtime,python,env)
    fd=os.open(args.output,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump(identity,stream,sort_keys=True)
        stream.write('\n')
    return identity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','config','python','megatron-root','ptxas','cuda-include','cc','session','master-addr'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--node',type=int,choices=(0,1),required=True)
    p.add_argument('--master-port',type=int,required=True)
    p.add_argument('--control-port',type=int,required=True)
    p.add_argument('--timeout-seconds',type=int,default=900)
    identity=prepare(p.parse_args())
    print(json.dumps({'status':'IDENTITY_PREPARED_ONLY','source_sha256':identity['source_sha256'],
                      'runtime_sha256':identity['runtime_sha256'],
                      'mapping_sha256':identity['mapping_sha256']},sort_keys=True))


if __name__=='__main__':
    main()
