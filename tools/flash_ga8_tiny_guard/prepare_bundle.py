"""Create an immutable-by-hash snapshot for the isolated GA8 comparison.

Only the probe changes from the pinned previous 5%-failure snapshot; the
fresh bundle also includes the independent, cooperative GPU guard. Preparing
this snapshot does not reserve GPUs, check runtime resources, or start work.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

BASE_SHA='cc8b268d83293aae68799c4d0e52fff3503de76214ec149fed37ed398d12d915'
OLD_PROBE_SHA='62269d3d5020af44808f0287c46bd65b1cf19225f789b0dc199179b5102fde7e'
NEW_PROBE_SHA='b97f3ca2a06fe712430e4224d8ced14bccf715ac191ea274a7c660a3060072a7'
HELPERS={
 'dual_guard.py':'f7f69f465579b9ee3e9f6774d05a120394b98e605cdc3578ba8541dc8f64e7ea',
 'outer_reaper.py':'4d941a84129f4e3f2021bd9e9c7d683db125deb677fa83a251224c9ea027285e',
 'node_monitor.py':'a4aab9bca8da1d41a0954423f177b9f0418b2ee9c315d53ae0becead510d14cb',
 'exec_shell.py':'5ee056141352af61fe2ed28bc77d182af388b2a761bfe507a8c7514bca466018',
 'verify_sources.py':'33ca53cc4f5bade8a0afec0bb4174ba481fb02982b1bf6653063e494ffc64054',
 'start.sh':'cefa40db14262486e9c3c5b8c400f6367b28ea93cc1ffe838219584b2284b26b',
}


def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check_file(root, relative):
 p=Path(relative)
 if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError('unsafe source path')
 x=root
 for part in p.parts:
  x=x/part
  if x.is_symlink():raise ValueError('source symlink')
 if not x.is_file() or not x.resolve().is_relative_to(root):raise ValueError('source missing or outside root')
 return x


def prepare(baseline, repo, out):
 baseline=Path(baseline).resolve(strict=True);repo=Path(repo).resolve(strict=True);out=Path(out)
 if not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists():
  raise ValueError('output must be a new absolute /tmp directory')
 manifest=check_file(baseline,'source.sha256')
 if digest(manifest)!=BASE_SHA:raise ValueError('original manifest mismatch')
 sources={};entries={}
 for line in manifest.read_text().splitlines():
  wanted,sep,name=line.partition('  ')
  if not sep or re.fullmatch('[0-9a-f]{64}',wanted) is None or name in entries:raise ValueError('bad manifest')
  f=check_file(baseline,name)
  if digest(f)!=wanted:raise ValueError('baseline file differs: '+name)
  entries[name]=wanted;sources[name]=f
 if entries.get('probe.py')!=OLD_PROBE_SHA:raise ValueError('old probe differs')
 new=check_file(repo,'tests/experimental/flash_next_ga8_matched_scaling.py')
 if digest(new)!=NEW_PROBE_SHA:raise ValueError('new probe differs')
 entries['probe.py']=NEW_PROBE_SHA;sources['probe.py']=new
 for name,wanted in HELPERS.items():
  dest='guard/'+name
  if dest in entries:raise ValueError('guard name collides with baseline')
  src=check_file(repo,'tools/flash_ga8_tiny_guard/'+name)
  if digest(src)!=wanted:raise ValueError('guard differs: '+name)
  entries[dest]=wanted;sources[dest]=src
 out.mkdir(mode=0o700)
 for name,source in sorted(sources.items()):
  dest=out/name;dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
  shutil.copyfile(source,dest)
  if digest(dest)!=entries[name]:raise RuntimeError('copied source changed: '+name)
 (out/'source.sha256').write_text(''.join(f'{h}  {name}\n' for name,h in sorted(entries.items())))
 return {'status':'PREPARED_NOT_STARTED','manifest_sha256':digest(out/'source.sha256'),
         'baseline_manifest_sha256':BASE_SHA,'old_probe_sha256':OLD_PROBE_SHA,
         'new_probe_sha256':NEW_PROBE_SHA,'entries':len(entries)}


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--repo',required=True);p.add_argument('--output',required=True)
 a=p.parse_args();print(json.dumps(prepare(a.baseline,a.repo,a.output),sort_keys=True))
