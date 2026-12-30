"""Stage pinned OMP16 runtime + separate two-GPU optimizer contract probe.

Preparation does not reserve GPUs or authorize a run. The 278-entry OMP16
source manifest remains unchanged; only a new test probe and guard are added.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

BASE_SHA='7f9ca118209fdfd7e43f74d627e764e0f62c9ffad36e29c50d59d49cb3d93dbe'
PROBE_SHA='470a5fc25c3760e7c28b4ada9f736a002c961a5f380a2f83bd892a22e25450eb'
HELPERS={
 'dual_guard.py':'918e6f92a3f307d03cbf3c102a0db949f5f1c389d3d1eab21c0ba8be8f7db414',
 'outer_reaper.py':'4d941a84129f4e3f2021bd9e9c7d683db125deb677fa83a251224c9ea027285e',
 'node_monitor.py':'a4aab9bca8da1d41a0954423f177b9f0418b2ee9c315d53ae0becead510d14cb',
 'exec_shell.py':'5ee056141352af61fe2ed28bc77d182af388b2a761bfe507a8c7514bca466018',
 'verify_sources.py':'83b085ab8ae61ad1731e58af5c9142340e11da410f28eeebcca5a314dd225fa3',
 'start.sh':'25b868be62aa3b348648c6ff4411e9f5d37b8d372fbb6589cdc4b6fd3bd32141',
}


def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check_file(root,relative):
 p=Path(relative)
 if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError('unsafe source path')
 x=root
 for part in p.parts:
  x=x/part
  if x.is_symlink():raise ValueError('source symlink')
 if not x.is_file() or not x.resolve().is_relative_to(root):raise ValueError('source missing or outside root')
 return x


def prepare(baseline,repo,out):
 baseline=Path(baseline).resolve(strict=True);repo=Path(repo).resolve(strict=True);out=Path(out)
 if not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists():
  raise ValueError('output must be a new absolute /tmp directory')
 manifest=check_file(baseline,'source.sha256')
 if digest(manifest)!=BASE_SHA:raise ValueError('original OMP16 manifest mismatch')
 sources={};entries={}
 for line in manifest.read_text().splitlines():
  wanted,sep,name=line.partition('  ')
  if not sep or re.fullmatch('[0-9a-f]{64}',wanted) is None or name in entries:raise ValueError('bad manifest')
  f=check_file(baseline,name)
  if digest(f)!=wanted:raise ValueError('baseline file differs: '+name)
  entries[name]=wanted;sources[name]=f
 if 'probe.py' in entries:raise ValueError('probe name collides with baseline')
 probe=check_file(repo,'tests/experimental/flash_ga4_omp_mfsdp_tiny.py')
 if digest(probe)!=PROBE_SHA:raise ValueError('optimizer contract probe differs')
 entries['probe.py']=PROBE_SHA;sources['probe.py']=probe
 for name,wanted in HELPERS.items():
  dest='guard/'+name
  if dest in entries:raise ValueError('guard name collides with baseline')
  src=check_file(repo,'tools/flash_omp16_tiny_guard/'+name)
  if digest(src)!=wanted:raise ValueError('guard differs: '+name)
  entries[dest]=wanted;sources[dest]=src
 out.mkdir(mode=0o700)
 for name,source in sorted(sources.items()):
  dest=out/name;dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
  shutil.copyfile(source,dest)
  if digest(dest)!=entries[name]:raise RuntimeError('copied source changed: '+name)
 (out/'source.sha256').write_text(''.join(f'{h}  {name}\n' for name,h in sorted(entries.items())))
 return {'status':'PREPARED_NOT_STARTED','manifest_sha256':digest(out/'source.sha256'),
         'baseline_manifest_sha256':BASE_SHA,'probe_sha256':PROBE_SHA,'entries':len(entries)}


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--repo',required=True);p.add_argument('--output',required=True)
 a=p.parse_args();print(json.dumps(prepare(a.baseline,a.repo,a.output),sort_keys=True))
