"""Capability-only diagnostic: no matmul, allocations or performance measurement."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys
import torch
from bench import load_library, checked_metadata


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--library',type=Path,required=True)
    ap.add_argument('--fake-cpu',action='store_true')
    args=ap.parse_args()
    if args.fake_cpu:
        if not os.environ.get('LD_PRELOAD','').endswith('qwen35_lt_fake.so') or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
            ap.error('fake CPU diagnosis requires fake preloaded and CUDA_VISIBLE_DEVICES empty')
        gpu='fake-cpu'
    else:
        if os.environ.get('LD_PRELOAD'):
            ap.error('GPU diagnosis must not use an interposition library')
        torch.cuda.set_device(0)
        gpu=torch.cuda.get_device_name(0)
        if 'H100' not in gpu: raise RuntimeError('expected H100')
    lib=load_library(args.library)
    # FC1 forward 16128x4096 @ 4096x24576, row/transpose strides.
    ctx=lib.lt_create(16128,24576,4096,4096,1,1,4096,0,32*1024*1024,128,1,9231)
    output={'gpu':gpu,'cublaslt_version':lib.lt_version(),'scope':'capability-only; no matmul or scoring'}
    if not ctx:
        output.update(status='failed_closed',error=(lib.lt_error() or b'unknown').decode())
        print(json.dumps(output),flush=True); return 2
    try:
        stats=(C.c_int64*8)()
        if lib.lt_stats(ctx,stats): raise RuntimeError('missing stats')
        metadata=checked_metadata(lib,ctx)
        output.update(status='capabilities_complete',stats=list(stats),algorithms=metadata)
        print(json.dumps(output),flush=True); return 0
    finally: lib.lt_destroy(ctx)

if __name__=='__main__': sys.exit(main())
