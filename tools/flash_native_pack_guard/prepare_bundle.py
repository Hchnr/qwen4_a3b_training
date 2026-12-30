"""Build a fresh integrity-pinned WORLD2 native-packing diagnostic bundle.

Preparation does not reserve GPU, access a training venv, or run the probe.
The final output path must be a new, non-symlink node-local /tmp directory.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import verify_sources

ROOT_FILES={'probe.py':'tools/experimental/flash_native_pack_mfsdp_tiny.py',
            'flash_native_pack_group.py':'tools/experimental/flash_native_pack_group.py',
            'flash_native_pack_gate.py':'tools/experimental/flash_native_pack_gate.py',
            'flash_rng_scope_observer.py':'tools/experimental/flash_rng_scope_observer.py'}
HELPERS=('audit_phase.py','dual_guard.py','exec_shell.py','node_monitor.py',
         'outer_reaper.py','pair.py','verify_sources.py')


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def regular(root,relative):
    rel=Path(relative)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:raise ValueError('unsafe source path')
    item=root
    for part in rel.parts:
        item=item/part
        if item.is_symlink():raise ValueError('source symlink forbidden')
    if not item.is_file() or not item.resolve().is_relative_to(root):raise ValueError('source missing')
    return item


def prepare(repo,output):
    repo=Path(repo).resolve(strict=True);out=Path(output)
    if (not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists()
            or out.resolve(strict=False)!=out):raise ValueError('fresh, nonsymlink /tmp output required')
    # Only tracked src files are eligible. Uncommitted changes inside the model
    # source are rejected; diagnostic files themselves are captured by hash.
    subprocess.run(['git','-C',str(repo),'diff','--quiet','HEAD','--','src'],check=True)
    raw=subprocess.run(['git','-C',str(repo),'ls-files','-z','src'],check=True,stdout=subprocess.PIPE).stdout
    paths=[x.decode() for x in raw.split(b'\0') if x]
    if not paths or any(not x.startswith('src/') for x in paths):raise ValueError('invalid tracked source inventory')
    files={f'srcroot/{name}':regular(repo,name) for name in paths}
    for dest,source in ROOT_FILES.items():files[dest]=regular(repo,source)
    if digest(files['probe.py'])!=verify_sources.PROBE_SHA:raise ValueError('probe differs from pinned guard')
    if digest(files['flash_rng_scope_observer.py'])!=verify_sources.SCOPE_OBSERVER_SHA:
        raise ValueError('RNG scope observer differs from pinned guard')
    for name in HELPERS:files['guard/'+name]=regular(repo,'tools/flash_native_pack_guard/'+name)
    hashes={name:digest(path) for name,path in files.items()}
    out.mkdir(mode=0o700)
    for name,source in sorted(files.items()):
        dest=out/name;dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        shutil.copyfile(source,dest)
        if digest(dest)!=hashes[name]:raise RuntimeError('copied source changed: '+name)
    manifest=out/'source.sha256'
    manifest.write_text(''.join(f'{value}  {name}\n' for name,value in sorted(hashes.items())))
    manifest_sha=digest(manifest)
    verified=verify_sources.verify_bundle(out,manifest_sha)
    return {'status':'PREPARED_NOT_STARTED','manifest_sha256':manifest_sha,'entries':len(files),
            'probe_sha256':verify_sources.PROBE_SHA,'verified':verified}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--repo',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();print(json.dumps(prepare(args.repo,args.output),sort_keys=True))
