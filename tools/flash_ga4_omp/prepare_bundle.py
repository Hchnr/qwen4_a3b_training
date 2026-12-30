#!/usr/bin/env python3
"""Copy the pinned GA4 v6 manifest and the exact opt-in OMP/final-gate delta."""
import argparse
import hashlib
from pathlib import Path
import shutil

BASE_MANIFEST_SHA = '05f91ec96b7e22dfb02cc5f32b5d00597f970477bc26586c68e2822dcfa4bf51'
REPLACEMENTS = {
    'monitor/admission.py': ('tools/experimental/diagnostic_supervision/admission.py', 'af02605eaff2f6ae3410b96f984b960e8afee1aac40715f4e8d20b5643a2053d'),
    'monitor/final_grace.py': ('tools/experimental/diagnostic_supervision/final_grace.py', '09ea95ce9e4cf81f2f8158a9c17c501980bb372eccb9c76734697c3c1e33aa61'),
    'monitor/final_peer.py': ('tools/experimental/diagnostic_supervision/final_peer.py', 'ef9203daffb441a2abd8b41673cf5b3430631e9bba7b02673dffd7fe56b33434'),
    'monitor/local_supervisor.py': ('tools/experimental/diagnostic_supervision/local_supervisor.py', 'c684ac09b841a8f967362c7ce19847eb22384f60a42b56c6d6b6f0130db7e46e'),
    'monitor/observer_cleanup.py': ('tools/experimental/diagnostic_supervision/observer_cleanup.py', '292139c8fed7596af78a05061c5f25b0ee30e5113fe8d84d279bdcdb1b35dabf'),
    'runtime_guard.py': ('tools/experimental/diagnostic_supervision/runtime_guard.py', 'd39216f359b439cc7b2bf7f339a450c2768c02cc4540e5ecb26a0c5b895e3cca'),
    'src/qwen_sft/megatron/callbacks.py': ('src/qwen_sft/megatron/callbacks.py', '1e0074f0b99cc2f30d28721ef861d752e5539b50ac83dc7e149e1003befc8880'),
    'src/qwen_sft/megatron/flash_next/bucketed_cpu_adamw.py': ('src/qwen_sft/megatron/flash_next/bucketed_cpu_adamw.py', 'f6cb9aeaf05132e19926f6110980fe1fb571773321e5d3db693ab91213900208'),
    'src/qwen_sft/megatron/flash_next/diagnostic_threads.py': ('src/qwen_sft/megatron/flash_next/diagnostic_threads.py', 'f3d6260493fb91b861846d9173b9d757adb3150d34e805bf1132fa6e36f039e3'),
    'src/qwen_sft/megatron/flash_next/exit_gate.py': ('src/qwen_sft/megatron/flash_next/exit_gate.py', '83b3188efbaac3551d9f55a5784d400b665dfad94741335529db4686f30111a6'),
    'src/qwen_sft/megatron/flash_next/memory_diagnostic.py': ('src/qwen_sft/megatron/flash_next/memory_diagnostic.py', '2f716a41306bf28e59b2f6214e3d0e88b742feb76243353efca5f682c911755e'),
    'src/qwen_sft/megatron/flash_next/mfu_window.py': ('src/qwen_sft/megatron/flash_next/mfu_window.py', '75482cfb743d6d8ed04c376c8781712ab0da42400b4e6b84caf921659f75cf64'),
    'src/qwen_sft/train.py': ('src/qwen_sft/train.py', '6d2d2d3936fd7ce3dbe35061b7ffc80ad43a03814555c2389d98161f539fbaa8'),
    'train_node.sh': ('tools/flash_ga4_omp/train_node.sh', '5dd40f48c895b0e19eb1da71df56f8a8905601d981ae083570aef3702a1a7d6e'),
}
NEW_SOURCES = frozenset(('monitor/admission.py', 'monitor/final_grace.py', 'monitor/final_peer.py', 'monitor/observer_cleanup.py', 'src/qwen_sft/megatron/flash_next/diagnostic_threads.py', 'src/qwen_sft/megatron/flash_next/exit_gate.py'))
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
        if name not in entries and name not in NEW_SOURCES: raise ValueError('unexpected new source')
        if name in entries and name in NEW_SOURCES: raise ValueError('new source collides with baseline')
        entries[name]=h
    a.output.mkdir(mode=0o700,parents=False,exist_ok=False)
    for name,h in sorted(entries.items()):
        rel=REPLACEMENTS.get(name,(name,None))[0]
        source=(repo if name in REPLACEMENTS else baseline)/rel
        dest=a.output/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        if sha(dest)!=h:raise ValueError('copy mismatch: '+name)
    (a.output/'source.sha256').write_text(''.join(f'{h}  {name}\n' for name,h in sorted(entries.items())))
    print('PASS: pinned v6 manifest, exact OMP/final-gate delta and source manifest',sha(a.output/'source.sha256'))
if __name__=='__main__':main()
