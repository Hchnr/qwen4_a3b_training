"""Verify all inherited locks and whole-node GPU idleness before a two-GPU contract."""
import os
from pathlib import Path
import subprocess
import sys
from precast_bundle_integrity import verify
from progress_contract_locks import verify as verify_locks


def main():
    if len(sys.argv)!=4: raise ValueError('expected bundle, output and digest')
    bundle,out=map(Path,sys.argv[1:3]); expected=sys.argv[3]
    verify(bundle,expected)
    raw=os.environ.get('QWEN_FLASH_SUPERVISOR_LOCK_FDS','')
    verify_locks(Path('/tmp'),range(8),[int(x) for x in raw.split(',') if x])
    def query(field):
        return subprocess.check_output(['nvidia-smi',field,'--format=csv,noheader,nounits'],
                                       text=True,timeout=10).strip().splitlines()
    rows=[[int(x.strip()) for x in line.split(',')] for line in query('--query-gpu=index,memory.used,utilization.gpu')]
    if len(rows)!=8 or {row[0] for row in rows}!=set(range(8)) or any(mem>3 or util for _,mem,util in rows):
        raise RuntimeError('GPU resource busy after all locks acquired')
    if query('--query-compute-apps=pid'): raise RuntimeError('GPU compute process present')
    script=bundle/'tests/experimental/launcher_signal_contract/progress_nccl_contract.py'
    os.execv(sys.executable,[sys.executable,str(script),'--bundle',str(bundle),'--output',str(out/'contract')])


if __name__=='__main__':main()
