#!/usr/bin/env python3
"""Copy the pinned GA4 v6 manifest and exactly four guarded OMP files."""
import argparse
import hashlib
from pathlib import Path
import shutil

BASE_MANIFEST_SHA = '05f91ec96b7e22dfb02cc5f32b5d00597f970477bc26586c68e2822dcfa4bf51'
REPLACEMENTS = {
    'src/qwen_sft/train.py': ('src/qwen_sft/train.py', 'ab95e1e1e534408de695204af1b433bfd07fce56a994fee8e225eb799a32c247'),
    'src/qwen_sft/megatron/flash_next/bucketed_cpu_adamw.py': ('src/qwen_sft/megatron/flash_next/bucketed_cpu_adamw.py', 'f6cb9aeaf05132e19926f6110980fe1fb571773321e5d3db693ab91213900208'),
    'src/qwen_sft/megatron/flash_next/diagnostic_threads.py': ('src/qwen_sft/megatron/flash_next/diagnostic_threads.py', 'f3d6260493fb91b861846d9173b9d757adb3150d34e805bf1132fa6e36f039e3'),
    'train_node.sh': ('tools/flash_ga4_omp/train_node.sh', '4b0184af7df6269c95846fcfb4586a9e8bd9b3f148055177a360e182c099ec4f'),
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--baseline',type=Path,required=True);ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    baseline=a.baseline.resolve(strict=True);repo=a.repo.resolve(strict=True)
    m=baseline/'source.sha256'
    if m.is_symlink() or sha(m)!=BASE_MANIFEST_SHA: raise ValueError('v6 baseline manifest mismatch')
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
        if name not in entries and name!='src/qwen_sft/megatron/flash_next/diagnostic_threads.py': raise ValueError('unexpected new source')
        entries[name]=h
    a.output.mkdir(mode=0o700,parents=False,exist_ok=False)
    for name,h in sorted(entries.items()):
        rel=REPLACEMENTS.get(name,(name,None))[0]
        source=(repo if name in REPLACEMENTS else baseline)/rel
        dest=a.output/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        if sha(dest)!=h:raise ValueError('copy mismatch: '+name)
    (a.output/'source.sha256').write_text(''.join(f'{h}  {name}\n' for name,h in sorted(entries.items())))
    print('PASS: pinned v6 manifest, exact OMP delta and source manifest',sha(a.output/'source.sha256'))
if __name__=='__main__':main()
