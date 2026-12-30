#!/usr/bin/env python3
"""Fail-closed CPU data-audit operator, explicitly does not authorize training.

The trusted manifest hashes, proof hash, session and UTC creation time must be
independently agreed on both hosts. Advisory locks do not reserve a machine.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SOURCES=('audit_data.py','ga2_admission.py','native4k_admission.py',
         'ga2_audit_node.sh','run_cpu_audit_node.sh','prepare_bundle.py',
         'ga2_preflight_gate.py','train_node.sh','start_node.sh')
ALIASES={'ga2-audit-node.sh':'ga2_audit_node.sh','ga2_admission.py':'ga2_admission.py',
         'native4k_admission.py':'native4k_admission.py','train_node.sh':'train_node.sh',
         'start-node.sh':'start_node.sh'}
HEX=re.compile(r'[0-9a-f]{64}\Z')
SESSION=re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{15,127}\Z')


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def manifest(root,expected):
    if root.is_symlink() or not root.is_dir():raise ValueError('invalid manifest root')
    p=root/'source.sha256'
    if not HEX.fullmatch(expected) or p.is_symlink() or digest(p)!=expected:
        raise ValueError('source manifest digest mismatch')
    entries={}
    for line in p.read_text().splitlines():
        sha,sep,name=line.partition('  '); path=Path(name)
        if (not sep or not HEX.fullmatch(sha) or path.is_absolute() or '..' in path.parts
                or str(path)!=name or name in entries):
            raise ValueError('invalid manifest entry')
        entries[name]=sha
    if not entries:raise ValueError('empty manifest')
    seen=set()
    for directory,dirs,files in os.walk(root,followlinks=False):
        for item in dirs+files:
            path=Path(directory)/item
            if path.is_symlink():raise ValueError('symlink within bundle')
        seen.update((Path(directory)/name).relative_to(root).as_posix() for name in files)
    if seen!=set(entries)|{'source.sha256'}:raise ValueError('manifest file set differs')
    for name,sha in entries.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or digest(path)!=sha:
            raise ValueError('manifest file mismatch: '+name)
    return entries


def check_bundle(bundle,source_sha,run_sha,proof,proof_sha):
    if bundle.is_symlink():raise ValueError('node-local bundle required')
    bundle=bundle.resolve(strict=True);root=bundle/'run';src=bundle/'audit/source'
    if not str(bundle).startswith('/tmp/'):raise ValueError('node-local bundle required')
    a=manifest(src,source_sha);b=manifest(root,run_sha)
    for name in SOURCES:
        path='tools/flash_native4k/'+name
        if path not in a or b.get(path)!=a[path]:raise ValueError('audit executable not bound: '+path)
    for path in a:
        if (path.startswith('src/qwen_sft/') or path.startswith('configs/')) and b.get(path)!=a[path]:
            raise ValueError('data source differs: '+path)
    for path in b:
        if (path.startswith('src/qwen_sft/') or path.startswith('configs/')) and a.get(path)!=b[path]:
            raise ValueError('extra data source: '+path)
    for alias,name in ALIASES.items():
        source='tools/flash_native4k/'+name
        if b.get(alias)!=a[source]:raise ValueError('launch alias differs: '+alias)
    proof=proof.resolve(strict=True)
    if not HEX.fullmatch(proof_sha) or not proof.is_file() or digest(proof)!=proof_sha:
        raise ValueError('proof digest mismatch')
    return {'source_sha256':source_sha,'run_sha256':run_sha,'proof_sha256':proof_sha}


def runtime_info(python):
    # Do not resolve symlinks: venv/bin/python often points to the base binary,
    # and invoking the resolved path silently exits the intended environment.
    python=Path(os.path.abspath(python))
    if not python.is_file() or not os.access(python,os.X_OK):raise ValueError('invalid runtime python')
    code=('import json,sys,torch,transformers,numpy,PIL; '
          'print(json.dumps({"executable":sys.executable,"prefix":sys.prefix,'
          '"base_prefix":sys.base_prefix,"torch":torch.__version__,'
          '"transformers":transformers.__version__,"numpy":numpy.__version__,'
          '"pillow":PIL.__version__},sort_keys=True))')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    result=subprocess.run([str(python),'-B','-c',code],env=env,capture_output=True,text=True,timeout=60,check=True)
    info=json.loads(result.stdout)
    if (info.get('executable')!=str(python) or info.get('prefix')==info.get('base_prefix')
            or Path(info.get('prefix',''))!=python.parent.parent):
        raise ValueError('runtime is not the selected virtual environment')
    return info


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--source-sha',required=True)
    p.add_argument('--run-sha',required=True);p.add_argument('--proof',type=Path,required=True);p.add_argument('--proof-sha',required=True)
    p.add_argument('--session',required=True);p.add_argument('--created-utc',required=True)
    p.add_argument('--node',type=int,choices=(0,1),required=True);p.add_argument('--phase',choices=('ga1','ga2'),required=True)
    p.add_argument('--master',required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--python',type=Path,required=True);p.add_argument('--megatron',type=Path,required=True)
    p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-io-confirmed',action='store_true')
    a=p.parse_args(argv)
    if not SESSION.fullmatch(a.session) or not 1024<=a.port<=65535:raise ValueError('invalid session or port')
    created=datetime.fromisoformat(a.created_utc.replace('Z','+00:00'))
    if created.tzinfo is None or created>datetime.now(timezone.utc):raise ValueError('invalid creation time')
    identity=check_bundle(a.bundle,a.source_sha,a.run_sha,a.proof,a.proof_sha)
    python=Path(os.path.abspath(a.python));megatron=a.megatron.resolve(strict=True)
    if not megatron.is_dir():raise ValueError('invalid pinned runtime')
    runtime=runtime_info(python)
    command=['bash',str(a.bundle/'run/ga2-audit-node.sh'),str(a.bundle),a.phase,str(a.node),a.master,str(a.port)]
    print(json.dumps({'identity':identity,'phase':a.phase,'node':a.node,'session':a.session,
                      'created_utc':a.created_utc,'runtime':runtime,'command':command,'training_authorization':False,
                      'execute':a.execute},sort_keys=True),flush=True)
    if not a.execute:return 0
    if not a.exclusive_io_confirmed:raise ValueError('independent resource check required')
    if (a.bundle/'audit'/a.phase/f'node{a.node}').exists():raise ValueError('output already exists')
    env={**os.environ,'FLASH_NATIVE4K_PYTHON':str(python),'FLASH_MEGATRON_CHECKOUT':str(megatron),
         'QWEN_FLASH_NATIVE4K_SOURCE_SHA256':a.source_sha,'QWEN_FLASH_AUDIT_SESSION':a.session,
         'QWEN_FLASH_AUDIT_NOT_BEFORE_UTC':a.created_utc,'PYTHONDONTWRITEBYTECODE':'1',
         'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    with open('/tmp/flash-ga2-realdata-audit.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Repeat immediately before spawn, after acquiring the cooperative lock.
        check_bundle(a.bundle,a.source_sha,a.run_sha,a.proof,a.proof_sha)
        if runtime_info(python)!=runtime:raise ValueError('runtime identity changed')
        return subprocess.run(command,env=env,check=False).returncode

if __name__=='__main__':sys.exit(main())
