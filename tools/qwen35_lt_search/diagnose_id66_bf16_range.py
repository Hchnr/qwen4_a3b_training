"""Diagnostic only: BF16 exponent range through checked raw ID66 and native TE.

The heuristic capability reports INPUT_16F despite BF16 matrix descriptors.
No elapsed times, optimizer, training or performance score is produced.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import torch
from bench import load_library

# (name, x exponent, weight exponent, alternating K signs)
CASES=(('ordinary_signed',0,0,False),('large_x',16,-16,False),
       ('large_weight',-16,16,False),('wide_x',30,-30,False),
       ('tiny_normal_x',-126,120,False),('tiny_normal_weight',120,-126,False),
       ('wide_signed_cancellation',30,-30,True))
SHAPES=((128,256,4096),(256,512,4096),(512,1024,4096),(1024,4096,4096))


def inputs(rows,cols,k,case,device):
    name,ex,ew,cancel=case
    row=torch.where(torch.arange(rows,device=device)%2==0,1.,-1.)
    col=torch.where(torch.arange(cols,device=device)%3==0,-1.,1.)
    signs=torch.where(torch.arange(k,device=device)%2==0,1.,-1.) if cancel else torch.ones(k,device=device)
    x=(row[:,None]*signs[None,:]).to(torch.bfloat16).mul_(math.ldexp(1.,ex)).contiguous()
    w=col[:,None].expand(cols,k).contiguous().to(torch.bfloat16).mul_(math.ldexp(1.,ew))
    scalar=(0 if cancel else k)*math.ldexp(1.,ex+ew)
    ref=(row[:,None]*col[None,:]*scalar).float().contiguous()
    return x,w,ref


def compare(out,ref):
    finite=bool(torch.isfinite(out).all())
    if not finite: return {'finite':False,'exact':False,'mismatched':None,'max_abs':None}
    delta=(out.float()-ref).abs()
    return {'finite':True,'exact':bool((delta==0).all()),
            'mismatched':int((delta!=0).sum()),'max_abs':float(delta.max())}


def metadata(lib,ctx):
    n=lib.lt_count(ctx)
    if n<1: raise RuntimeError('no checked heuristic metadata')
    values=[]
    for i in range(n):
        cfg=(C.c_int*9)();ws=C.c_size_t();flags=C.c_uint64()
        if lib.lt_raw_metadata(ctx,i,cfg,C.byref(ws),C.byref(flags)): raise RuntimeError('missing heuristic metadata')
        values.append({'index':i,'config':list(cfg),'workspace_bytes':ws.value,'numerical_flags':flags.value})
    return values


def cpu_test():
    for case in CASES:
        x,w,ref=inputs(9,11,32,case,'cpu')
        assert bool(torch.isfinite(x).all()) and bool(torch.isfinite(w).all())
        assert x.stride()==(32,1) and w.T.stride()==(1,32)
        assert torch.equal(x.float()@w.float().T,ref),case
        assert compare(ref,ref)['exact']
    wrong=ref.clone();wrong[-1,-1]+=1
    assert not compare(wrong,ref)['exact']
    wrong=ref.clone();wrong[-1,-1]=float('nan')
    assert not compare(wrong,ref)['finite']
    assert len(CASES)==7 and all(k==4096 for _,_,k in SHAPES)
    print('CPU PASS: signed BF16 extrema, FP32 reference, cancellation, strides, incorrect/nonfinite rejection')


def diagnose(library):
    from transformer_engine.pytorch.cpp_extensions import general_gemm
    if os.environ.get('LD_PRELOAD'): raise RuntimeError('GPU diagnostic must not preload interposers')
    torch.cuda.set_device(0);device=torch.device('cuda:0')
    if 'H100' not in torch.cuda.get_device_name(device): raise RuntimeError('expected H100')
    lib=load_library(library)
    context=None; supported=[]; metadata_by_shape=[]
    for m,n,k in SHAPES:
        ctx=lib.lt_create(m,n,k,k,1,1,k,0,32*1024*1024,128,2,9231)
        if not ctx:
            metadata_by_shape.append({'shape':[m,n,k],'error':(lib.lt_error() or b'unknown').decode()});continue
        try:
            met=metadata(lib,ctx)
            ids=[v for v in met if v['config'][0]==66 and v['config'][2]==1 and v['config'][3]==0 and v['numerical_flags']==0x10202]
            metadata_by_shape.append({'shape':[m,n,k],'checked_heuristics':met,'id66_count':len(ids)})
            if ids:
                context=ctx;ctx=None;supported=ids;break
        finally:
            if ctx:lib.lt_destroy(ctx)
    output={'scope':'single GPU numerical diagnostic only; no timers, training, gradient, or MFU',
            'gpu':torch.cuda.get_device_name(device),'torch':str(torch.__version__),
            'cuda':torch.version.cuda,'cublaslt_version':lib.lt_version(),
            'library_sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
            'metadata_by_shape':metadata_by_shape}
    if context is None:
        output.update(status='INCONCLUSIVE',reason='ID66 not returned by AlgoCheck heuristics for small shapes')
        return output
    try:
        m,n,k=metadata_by_shape[-1]['shape']
        native=torch.empty((m,n),device=device,dtype=torch.bfloat16)
        candidate=torch.empty_like(native)
        workspace=torch.empty(32*1024*1024,device=device,dtype=torch.uint8)
        stream=torch.cuda.current_stream(device).cuda_stream
        results=[]
        for case in CASES:
            x,w,ref=inputs(m,n,k,case,device)
            if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(w).all()): raise RuntimeError('nonfinite BF16 diagnostic input')
            native.fill_(float('nan'))
            general_gemm(w,x,out=native,out_dtype=torch.bfloat16,layout='TN',grad=False)
            torch.cuda.synchronize(device)
            row={'name':case[0],'x_exponent':case[1],'weight_exponent':case[2],
                 'alternating_k_signs':case[3], 'native_te':compare(native,ref),'id66':[]}
            for alg in supported:
                candidate.fill_(float('nan'))
                status=lib.lt_range_probe(context,alg['index'],x.data_ptr(),w.T.data_ptr(),candidate.data_ptr(),
                                  workspace.data_ptr(),stream)
                if status: raise RuntimeError(f'checked ID66 launch failed: {status}; index {alg["index"]}')
                torch.cuda.synchronize(device)
                row['id66'].append({'algorithm':alg,'vs_fp32_reference':compare(candidate,ref),
                                    'vs_te':compare(candidate,native.float())})
            results.append(row)
        valid=all(r['native_te']['finite'] and r['native_te']['exact'] and all(
                    x['vs_fp32_reference']['finite'] and x['vs_fp32_reference']['exact'] and
                    x['vs_te']['finite'] and x['vs_te']['exact'] for x in r['id66']) for r in results)
        output.update(status='PASS' if valid else 'DIVERGENCE',cases=results,
                      caveat='Powers of two only; no full-range proof, gradient or optimizer equivalence')
        return output
    finally:lib.lt_destroy(context)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--cpu-test',action='store_true')
    ap.add_argument('--library',type=Path);ap.add_argument('--output',type=Path);args=ap.parse_args()
    if args.cpu_test:cpu_test();return 0
    if not args.library or not args.library.is_file() or not args.output:ap.error('existing --library and new --output required')
    try: data=diagnose(args.library)
    except Exception as exc: data={'status':'ERROR','error':f'{type(exc).__name__}: {exc}'}
    with args.output.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
    print(json.dumps({'status':data['status'],'output':str(args.output)}),flush=True)
    return 0 if data['status']=='PASS' else 2

if __name__=='__main__':sys.exit(main())
