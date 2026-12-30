#!/usr/bin/env python3
"""Copy the pinned OMP8 manifest and exactly two OMP16 whitelist files."""
import argparse
import hashlib
from pathlib import Path
import shutil

BASE_MANIFEST_SHA = 'a4e958a29bf41a7e89fefd989fe75d7ffcc911ea62b21c469288be334bebd8f7'
REPLACEMENTS = {
    'src/qwen_sft/megatron/flash_next/diagnostic_threads.py': ('src/qwen_sft/megatron/flash_next/diagnostic_threads.py', 'd04e14735d2948144819b1f4e18d9913758f822029da31cd0ef8be62d27147d6'),
    'train_node.sh': ('tools/flash_ga4_omp/train_node.sh', 'eba4ac65ff7c5f49420437175b1ab7ab6fa4646022597bc4684ebd16efb772db'),
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--baseline',type=Path,required=True);ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    baseline=a.baseline.resolve(strict=True);repo=a.repo.resolve(strict=True)
    m=baseline/'source.sha256'
    if m.is_symlink() or sha(m)!=BASE_MANIFEST_SHA: raise ValueError('OMP8 baseline manifest mismatch')
    entries={}
    for line in m.read_text().splitlines():
        h,sep,name=line.partition('  ');p=Path(name)
        if not sep or len(h)!=64 or any(c not in '0123456789abcdef' for c in h) or p.is_absolute() or '..' in p.parts or name in entries: raise ValueError('unsafe source manifest')
        source=baseline/p
        if source.is_symlink() or not source.is_file() or sha(source)!=h: raise ValueError('baseline file mismatch: '+name)
        entries[name]=h
    for name,(rel,h) in REPLACEMENTS.items():
        p=repo/rel
        if p.is_symlink() or not p.is_file() or sha(p)!=h: raise ValueError('candidate source mismatch: '+rel)
        if name not in entries: raise ValueError('unexpected new source')
        entries[name]=h
    a.output.mkdir(mode=0o700,parents=False,exist_ok=False)
    for name,h in sorted(entries.items()):
        rel=REPLACEMENTS.get(name,(name,None))[0]
        source=(repo if name in REPLACEMENTS else baseline)/rel
        dest=a.output/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        if sha(dest)!=h:raise ValueError('copy mismatch: '+name)
    (a.output/'source.sha256').write_text(''.join(f'{h}  {name}\n' for name,h in sorted(entries.items())))
    print('PASS: pinned OMP8 manifest, exact OMP16 whitelist delta and source manifest',sha(a.output/'source.sha256'))
if __name__=='__main__':main()
