"""Eight-GPU cuBLASLt heuristic search for the six actual Qwen3.5 FFN GEMMs.

Run only on an idle dedicated node. The standalone CPU test does not touch CUDA.
"""
import argparse
import ctypes as C
import hashlib
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import statistics

import torch
import torch.distributed as dist

ROWS = 16128
UP_INPUT, UP_OUTPUT = 4096, 24576
DOWN_INPUT, DOWN_OUTPUT = 12288, 4096
PHASES = ('forward', 'input_grad', 'weight_grad')


def operands(rows, input_width, output_width, phase, device):
    x = torch.randn(rows, input_width, dtype=torch.bfloat16, device=device)
    weight = torch.randn(output_width, input_width, dtype=x.dtype, device=device)
    if phase == 'forward':
        return x, weight.T, weight, x, 'TN'
    grad = torch.randn(rows, output_width, dtype=x.dtype, device=device)
    if phase == 'input_grad':
        return grad, weight, weight, grad, 'NN'
    if phase == 'weight_grad':
        return grad.T, x, x, grad, 'NT'
    raise ValueError(phase)


def config_list(include_fp32=False):
    configs = [(projection, phase, inp, out, 'bf16')
               for projection, inp, out in (('fc1', UP_INPUT, UP_OUTPUT), ('fc2', DOWN_INPUT, DOWN_OUTPUT))
               for phase in PHASES]
    if include_fp32:
        configs += [(projection, 'weight_grad', inp, out, 'fp32_probe')
                    for projection, inp, out in (('fc1', UP_INPUT, UP_OUTPUT), ('fc2', DOWN_INPUT, DOWN_OUTPUT))]
    return configs


def balanced_orders(count, warmup, repeats, seed):
    # Paired random/reverse orders avoid consistently favoring the first candidate.
    if count < 1 or warmup < 2 or warmup % 2 or repeats < 6 or repeats % 2:
        raise ValueError('at least one candidate, two warmups, and even repeats >= 6 required')
    result = []
    rng = random.Random(seed)
    for i in range(warmup + repeats):
        if i % 2 == 0:
            order = list(range(count)); rng.shuffle(order)
        else:
            order = list(reversed(order))
        result.append(tuple(order))
    return result


def percentile(values, q):
    vals = sorted(values)
    if not vals or not all(math.isfinite(x) for x in vals):
        raise ValueError('empty or nonfinite timing')
    idx = (len(vals) - 1) * q
    lo, hi = math.floor(idx), math.ceil(idx)
    return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)


def checked_metadata(lib, context):
    count = lib.lt_count(context)
    if count < 1:
        raise RuntimeError('no checked algorithms')
    all_metadata = []
    for i in range(count):
        values = (C.c_int * 9)(); workspace = C.c_size_t(); flags=C.c_uint64()
        if lib.lt_metadata(context, i, values, C.byref(workspace), C.byref(flags)):
            raise RuntimeError('algorithm metadata incomplete; refusing to benchmark')
        all_metadata.append({'config': list(values), 'workspace_bytes': workspace.value, 'numerical_flags':flags.value})
    return all_metadata


def load_library(path):
    lib = C.CDLL(str(path))
    lib.lt_error.restype = C.c_char_p
    lib.lt_version.restype = C.c_size_t
    lib.lt_layout.argtypes = [C.c_int64] * 7 + [C.POINTER(C.c_int64)]
    lib.lt_layout.restype = C.c_int
    lib.lt_create.argtypes = [C.c_int64] * 7 + [C.c_int, C.c_size_t, C.c_int, C.c_int, C.c_uint64]
    lib.lt_create.restype = C.c_void_p
    lib.lt_count.argtypes = [C.c_void_p]; lib.lt_count.restype = C.c_int
    lib.lt_metadata.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_size_t), C.POINTER(C.c_uint64)]
    lib.lt_metadata.restype = C.c_int
    lib.lt_raw_metadata.argtypes = list(lib.lt_metadata.argtypes); lib.lt_raw_metadata.restype = C.c_int
    lib.lt_run.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 5
    lib.lt_run.restype = C.c_int
    lib.lt_range_probe.argtypes = list(lib.lt_run.argtypes); lib.lt_range_probe.restype = C.c_int
    lib.lt_stats.argtypes = [C.c_void_p, C.POINTER(C.c_int64)]; lib.lt_stats.restype = C.c_int
    lib.lt_reservoir_test.argtypes = [C.c_int,C.c_int,C.c_uint64,C.POINTER(C.c_int)]; lib.lt_reservoir_test.restype = C.c_int
    lib.lt_unique_test.argtypes = [C.POINTER(C.c_int32),C.c_int]; lib.lt_unique_test.restype = C.c_int
    lib.lt_flags_allowed.argtypes = [C.c_uint64]; lib.lt_flags_allowed.restype = C.c_int
    lib.lt_destroy.argtypes = [C.c_void_p]; lib.lt_destroy.restype = None
    return lib


def validate_sample(out, row_indices, col_indices, reference, native, tolerance, native_out):
    # Test all outputs for finite values, not just the sampled dot products.
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError('nonfinite or unwritten output')
    sample = out[row_indices, col_indices].float()
    denominator = reference.norm().clamp_min(1e-12)
    relative = float((sample - reference).norm() / denominator)
    relative_native = float((sample - native).norm() / native.norm().clamp_min(1e-12))
    if not math.isfinite(relative) or not math.isfinite(relative_native):
        raise RuntimeError('nonfinite numerical metric')
    if relative > tolerance or relative_native > tolerance:
        raise RuntimeError(f'sampled error failed: FP32={relative}, native={relative_native}, limit={tolerance}')
    # Compare the entire result against TE in bounded FP32 chunks; require finite
    # values and a full-output error, instead of extrapolating from the samples.
    delta_sq = torch.zeros((),dtype=torch.float64,device=out.device)
    native_sq = torch.zeros_like(delta_sq)
    max_abs = torch.zeros((),dtype=torch.float32,device=out.device)
    for start in range(0,out.shape[0],1024):
        candidate_chunk=out[start:start+1024].float()
        native_chunk=native_out[start:start+1024].float()
        delta=(candidate_chunk-native_chunk).abs()
        delta_sq += (delta*delta).sum(dtype=torch.float64)
        native_sq += (native_chunk*native_chunk).sum(dtype=torch.float64)
        max_abs = torch.maximum(max_abs,delta.max())
    full_native=float(torch.sqrt(delta_sq/native_sq.clamp_min(1e-24)))
    max_abs=float(max_abs)
    if not math.isfinite(full_native) or not math.isfinite(max_abs) or full_native>tolerance:
        raise RuntimeError(f'full-output native error failed: {full_native}, max_abs={max_abs}')
    return {'fp32_relative_l2': relative, 'native_relative_l2': relative_native,
            'full_native_relative_l2': full_native, 'native_max_abs': max_abs}


def collective_checked(fn):
    """All ranks report failures before continuing; failed candidates are never ranked."""
    try:
        value, error = fn(), None
    except Exception as exc:
        value, error = None, f'{type(exc).__name__}: {exc}'
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(e is not None for e in errors):
        raise RuntimeError('rank failure: ' + repr(errors))
    return value


def measure(lib, cfg, device, args):
    from transformer_engine.pytorch.cpp_extensions import general_gemm
    name, phase, input_width, output_width, precision = cfg
    if dist.get_rank()==0: print(json.dumps({'event':'shape_start','projection':name,'phase':phase,'precision':precision}),flush=True)
    torch.manual_seed(args.seed + dist.get_rank())
    left, right, first, second, layout = operands(ROWS, input_width, output_width, phase, device)
    m, k = left.shape; k2, n = right.shape
    if k != k2: raise ValueError('operand mismatch')
    dtype = torch.float32 if precision == 'fp32_probe' else torch.bfloat16
    out = torch.empty((m, n), dtype=dtype, device=device)
    native_out = torch.empty_like(out)
    workspace = torch.empty(args.workspace_mib * 1024 * 1024, dtype=torch.uint8, device=device)
    context = collective_checked(lambda: create_context(lib,m,n,k,left,right,precision,args))
    try:
        metadata = collective_checked(lambda: checked_metadata(lib,context))
        raw_stats=(C.c_int64*8)()
        if lib.lt_stats(context,raw_stats): raise RuntimeError('missing enumeration statistics')
        stats=dict(zip(('heuristic_returned','heuristic_unique','ids_returned','ids_unsupported',
                        'combinations_checked','legal_combinations','duplicates','enumerated_selected'),list(raw_stats),strict=True))
        gathered = [None] * dist.get_world_size(); dist.all_gather_object(gathered,(metadata,stats))
        if any(x != (metadata,stats) for x in gathered):
            raise RuntimeError('algorithm identities/order differ by rank; refusing incomparable timings')
        if dist.get_rank()==0: print(json.dumps({'event':'algorithms_ready','projection':name,'phase':phase,'count':len(metadata),'stats':stats}),flush=True)
        stream = torch.cuda.current_stream(device).cuda_stream
        def candidate(i):
            status = lib.lt_run(context, i, left.data_ptr(), right.data_ptr(), out.data_ptr(),
                                workspace.data_ptr() if workspace.numel() else 0, stream)
            if status: raise RuntimeError(f'cuBLASLt matmul rejected candidate {i}: {status}')
        def native():
            return general_gemm(first, second, out=native_out, out_dtype=dtype,
                                layout=layout, grad=phase != 'forward')
        dist.barrier()
        collective_checked(lambda: (native(), torch.cuda.synchronize(device)))
        indices = torch.arange(args.samples, device=device, dtype=torch.long)
        ri, ci = indices * 181 % m, indices * 509 % n
        reference = (left[ri].float() * right[:,ci].T.float()).sum(dim=1)
        native_sample = native_out[ri,ci].float()
        collective_checked(lambda: validate_sample(native_out,ri,ci,reference,native_sample,args.tolerance,native_out))
        errors = []
        for i in range(len(metadata)):
            dist.barrier(); out.fill_(float('nan'))
            collective_checked(lambda: (candidate(i), torch.cuda.synchronize(device)))
            errors.append(collective_checked(lambda: validate_sample(out,ri,ci,reference,native_sample,args.tolerance,native_out)))
            if dist.get_rank()==0 and (i+1)%16==0: print(json.dumps({'event':'validation_progress','projection':name,'phase':phase,'completed':i+1,'total':len(metadata)}),flush=True)
        # Native TE is included in every randomly ordered paired round.
        times = [[] for _ in range(len(metadata)+1)]
        starts = torch.cuda.Event(enable_timing=True); ends = torch.cuda.Event(enable_timing=True)
        for round_i, order in enumerate(balanced_orders(len(times),args.warmup,args.repeats,args.seed)):
            for index in order:
                torch.cuda.synchronize(device); dist.barrier()
                def timed():
                    starts.record()
                    if index == len(metadata): native()
                    else: candidate(index)
                    ends.record(); ends.synchronize()
                    return starts.elapsed_time(ends)
                elapsed = collective_checked(timed)
                if round_i >= args.warmup: times[index].append(elapsed)
        records = [None] * dist.get_world_size()
        dist.all_gather_object(records, {'timings_ms':times,'errors':errors})
        summary=[]
        for i in range(len(times)):
            slowest=[max(values) for values in zip(*(r['timings_ms'][i] for r in records), strict=True)]
            summary.append({'name':'te' if i==len(metadata) else 'lt_'+str(i),
                            'p50_ms':statistics.median(slowest), 'p95_ms':percentile(slowest,.95),
                            'algorithm':None if i==len(metadata) else metadata[i],
                            'max_fp32_relative_l2':None if i==len(metadata) else max(r['errors'][i]['fp32_relative_l2'] for r in records),
                            'max_native_relative_l2':None if i==len(metadata) else max(r['errors'][i]['native_relative_l2'] for r in records),
                            'max_full_native_relative_l2':None if i==len(metadata) else max(r['errors'][i]['full_native_relative_l2'] for r in records),
                            'max_native_abs':None if i==len(metadata) else max(r['errors'][i]['native_max_abs'] for r in records)})
        if dist.get_rank()==0: print(json.dumps({'event':'shape_complete','projection':name,'phase':phase}),flush=True)
        return {'projection':name,'phase':phase,'precision':precision,'shape':[m,n,k],
                'left_stride':list(left.stride()),'right_stride':list(right.stride()),'te_layout':layout,
                'search_stats':stats,'calls_per_step':128,'summary':summary,'per_rank':records}
    finally:
        lib.lt_destroy(context)


def create_context(lib,m,n,k,left,right,precision,args):
    c = lib.lt_create(m,n,k,*left.stride(),*right.stride(),int(precision=='fp32_probe'),
                      args.workspace_mib*1024*1024,args.algorithms,int(args.enumerate_ids),args.search_seed)
    if not c: raise RuntimeError((lib.lt_error() or b'unknown cuBLASLt error').decode())
    return c


def cpu_test(library=None):
    # Actual FFN shapes and exact logical strides, tested at reduced matrix sizes.
    for name, inp, out in (('fc1', 5, 14),('fc2', 7, 5)):
        for phase in PHASES:
            a,b,*_ = operands(11,inp,out,phase,'cpu')
            expected = {'forward':(11,out,inp), 'input_grad':(11,inp,out), 'weight_grad':(out,inp,11)}[phase]
            assert (a.shape[0],b.shape[1],a.shape[1]) == expected
            product = a.float() @ b.float()
            assert product.shape == expected[:2]
            assert torch.allclose(product, (b.float().T @ a.float().T).T, atol=2e-5, rtol=2e-5)
            assert (a.stride(0)==1) != (a.stride(1)==1)
            assert (b.stride(0)==1) != (b.stride(1)==1)
    for _, phase, inp, out, _ in config_list():
        a,b,*_ = operands(ROWS,inp,out,phase,'meta')
        expected = {'forward':(ROWS,out,inp), 'input_grad':(ROWS,inp,out), 'weight_grad':(out,inp,ROWS)}[phase]
        assert (a.shape[0],b.shape[1],a.shape[1]) == expected
        assert (a.stride(0)==1) != (a.stride(1)==1)
        assert (b.stride(0)==1) != (b.stride(1)==1)
    if library is not None:
        lib = load_library(library)
        for _, phase, inp, out, _ in config_list():
            a,b,*_ = operands(ROWS,inp,out,phase,'meta')
            m,k=a.shape; n=b.shape[1]; values=(C.c_int64*8)()
            assert lib.lt_layout(m,n,k,*a.stride(),*b.stride(),values)==0
            ta,ar,ac,ald,tb,br,bc,bld=values
            assert (ta,tb) == {'forward':(1,0), 'input_grad':(0,0), 'weight_grad':(0,1)}[phase]
            assert (ar,ac)==((n,k) if ta==0 else (k,n))
            assert (br,bc)==((k,m) if tb==0 else (m,k))
            assert ald == (b.stride(0) if ta==0 else b.stride(1))
            assert bld == (a.stride(0) if tb==0 else a.stride(1))
        invalid=(C.c_int64*8)()
        assert lib.lt_layout(11,7,5,1,1,7,1,invalid)!=0
        assert lib.lt_layout(11,7,5,4,1,7,1,invalid)!=0
        first=(C.c_int*10)(); repeat=(C.c_int*10)(); other=(C.c_int*10)()
        assert lib.lt_reservoir_test(100,10,9231,first)==0
        assert lib.lt_reservoir_test(100,10,9231,repeat)==0
        assert lib.lt_reservoir_test(100,10,9232,other)==0
        assert list(first)==list(repeat) and len(set(first))==10 and list(first)!=list(other)
        assert all(0<=v<100 for v in first)
        assert lib.lt_reservoir_test(9,10,9231,first)!=0
        configs=(C.c_int32*27)(*([1]*18+[1]*8+[2]))
        assert lib.lt_unique_test(configs,3)==2
        assert lib.lt_flags_allowed(0x20200)==1  # BF16 input, FP32 accumulator
        assert lib.lt_flags_allowed(0x20100)==0  # FP16 accumulator
        assert lib.lt_flags_allowed(0x40200)==0  # TF32 input
        assert lib.lt_flags_allowed(0)==0
    # A wrong element outside the FP32 sample must still fail the full-output
    # TE comparison, and a nonfinite element anywhere must fail as well.
    reference_out=torch.ones((11,7),dtype=torch.bfloat16)
    rows=torch.tensor([0,1,2,3]); cols=torch.tensor([0,1,2,3])
    sampled=torch.ones(4)
    validate_sample(reference_out,rows,cols,sampled,sampled,.008,reference_out)
    corrupt=reference_out.clone(); corrupt[-1,-1]=100
    try: validate_sample(corrupt,rows,cols,sampled,sampled,.008,reference_out)
    except RuntimeError: pass
    else: raise AssertionError('unsampled output corruption accepted')
    corrupt=reference_out.clone(); corrupt[-1,-1]=float('nan')
    try: validate_sample(corrupt,rows,cols,sampled,sampled,.008,reference_out)
    except RuntimeError: pass
    else: raise AssertionError('nonfinite output accepted')
    orders=balanced_orders(17,2,6,123)
    assert len(orders)==8 and all(tuple(reversed(orders[i]))==orders[i+1] for i in range(0,8,2))
    assert len(config_list())==6 and len(config_list(True))==8
    try: balanced_orders(1,1,5,0)
    except ValueError: pass
    else: raise AssertionError('invalid schedule accepted')
    print('CPU PASS: actual FC1/FC2 layouts, transposed weight gradients, scheduling and fail-closed limits')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cpu-test',action='store_true'); ap.add_argument('--library',type=Path)
    ap.add_argument('--output',type=Path); ap.add_argument('--workspace-mib',type=int,default=32)
    ap.add_argument('--algorithms',type=int,default=128); ap.add_argument('--warmup',type=int,default=2)
    ap.add_argument('--repeats',type=int,default=6); ap.add_argument('--samples',type=int,default=256)
    ap.add_argument('--tolerance',type=float,default=.008); ap.add_argument('--seed',type=int,default=71)
    ap.add_argument('--probe-fp32-wgrad',action='store_true')
    ap.add_argument('--enumerate-ids',action='store_true')
    ap.add_argument('--search-seed',type=int,default=9231); args=ap.parse_args()
    if args.cpu_test: cpu_test(args.library); return
    if not args.library or not args.output or not args.library.is_file(): ap.error('existing --library and --output required')
    if not 0<=args.workspace_mib<=512 or not 1<=args.algorithms<=512 or args.samples<128 or not 0<args.tolerance<=.008:
        ap.error('workspace, algorithm count, sample count or tolerance out of bounds')
    if args.enumerate_ids and (args.workspace_mib>32 or args.algorithms>128 or args.search_seed<0):
        ap.error('ID enumeration requires workspace <=32 MiB, <=128 candidates, nonnegative seed')
    balanced_orders(1,args.warmup,args.repeats,args.seed)
    rank=int(os.environ['LOCAL_RANK']); device=torch.device('cuda',rank); torch.cuda.set_device(device)
    dist.init_process_group('gloo',timeout=timedelta(minutes=10))
    try:
        if dist.get_world_size()!=8 or int(os.environ['LOCAL_WORLD_SIZE'])!=8: raise ValueError('requires eight GPUs on one node')
        if 'H100' not in torch.cuda.get_device_name(device): raise ValueError('requires H100')
        lib=load_library(args.library)
        results=[measure(lib,cfg,device,args) for cfg in config_list(args.probe_fp32_wgrad)]
        if dist.get_rank()==0:
            base=best=0.0
            for r in results:
                if r['precision']!='bf16': continue
                base+=r['summary'][-1]['p50_ms']*r['calls_per_step']
                best+=min(x['p50_ms'] for x in r['summary'])*r['calls_per_step']
            payload={'schema':'qwen35_lt_search_v1','torch':str(torch.__version__),'cuda':torch.version.cuda,
                     'cublaslt_version':lib.lt_version(),'gpu':torch.cuda.get_device_name(device),
                     'bench_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     'backend_sha256':hashlib.sha256(Path(__file__).with_name('lt_backend.cpp').read_bytes()).hexdigest(),
                     'library_sha256':hashlib.sha256(args.library.read_bytes()).hexdigest(),'seed':args.seed,
                     'workspace_mib':args.workspace_mib,'requested_algorithms':args.algorithms,'warmup':args.warmup,
                     'repeats':args.repeats,'samples':args.samples,'tolerance':args.tolerance,
                     'enumerate_ids':args.enumerate_ids,'search_seed':args.search_seed,
                     'weighted_te_ms_per_step':base,'weighted_best_ms_per_step':best,
                     'weighted_candidate_delta_ms_per_step':base-best,
                     'caveat':'microbenchmark; no NCCL contention or production equivalence; FP32 wgrad is diagnostic only',
                     'results':results}
            with args.output.open('x') as f: json.dump(payload,f,indent=2,allow_nan=False)
    finally:
        dist.destroy_process_group()

if __name__=='__main__': main()
