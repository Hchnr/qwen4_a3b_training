"""Report checked raw heuristic metadata and flags, without any GEMM or scoring."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys
import torch
from bench import load_library


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--library',type=Path,required=True)
    ap.add_argument('--fake-cpu',action='store_true'); args=ap.parse_args()
    if args.fake_cpu:
        if not os.environ.get('LD_PRELOAD','').endswith('qwen35_lt_fake.so') or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
            ap.error('fake CPU diagnosis requires fake preloaded and CUDA_VISIBLE_DEVICES empty')
        gpu='fake-cpu'
    else:
        if os.environ.get('LD_PRELOAD'): ap.error('GPU diagnosis must not use interposition')
        torch.cuda.set_device(0);gpu=torch.cuda.get_device_name(0)
        if 'H100' not in gpu: raise RuntimeError('expected H100')
    lib=load_library(args.library)
    ctx=lib.lt_create(16128,24576,4096,4096,1,1,4096,0,32*1024*1024,128,2,9231)
    if not ctx:
        print(json.dumps({'status':'failed_closed','error':(lib.lt_error() or b'unknown').decode()}));return 2
    try:
        stats=(C.c_int64*8)()
        if lib.lt_stats(ctx,stats): raise RuntimeError('missing statistics')
        values=[]
        for i in range(lib.lt_count(ctx)):
            config=(C.c_int*9)(); ws=C.c_size_t();flags=C.c_uint64()
            if lib.lt_raw_metadata(ctx,i,config,C.byref(ws),C.byref(flags)):
                raise RuntimeError(f'metadata unavailable for heuristic {i}')
            values.append({'config':list(config),'workspace_bytes':ws.value,'numerical_flags':flags.value,
                           'flags_hex':hex(flags.value),'bf16_fp32_allowed':bool(lib.lt_flags_allowed(flags.value))})
        print(json.dumps({'status':'diagnostic_only','gpu':gpu,'cublaslt_version':lib.lt_version(),
                          'scope':'raw AlgoCheck heuristic metadata only; no matmul or scoring',
                          'stats':list(stats),'heuristics':values}),flush=True)
        return 0
    finally: lib.lt_destroy(ctx)

if __name__=='__main__': sys.exit(main())
