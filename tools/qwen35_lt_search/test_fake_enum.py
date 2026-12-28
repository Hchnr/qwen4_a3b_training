"""CPU-only fake-cuBLAS contract; must run with fake_cublaslt.so preloaded."""
import ctypes as C
import os
import sys
from pathlib import Path
from bench import load_library, checked_metadata

assert os.environ.get('LD_PRELOAD','').endswith('qwen35_lt_fake.so'), 'fake library must be preloaded'
lib=load_library(Path(sys.argv[1]))

def build(seed=9231):
    return lib.lt_create(16128,24576,4096,4096,1,1,4096,0,32*1024*1024,4,1,seed)

def read_context(seed):
    ctx=build(seed)
    assert ctx, lib.lt_error().decode()
    try:
        stats=(C.c_int64*8)(); assert lib.lt_stats(ctx,stats)==0
        return checked_metadata(lib,ctx),list(stats)
    finally: lib.lt_destroy(ctx)

first,stats=read_context(9231)
repeat,repeat_stats=read_context(9231)
other,other_stats=read_context(9232)
assert first==repeat and stats==repeat_stats and stats==other_stats
assert stats == [2,2,2,1,24,10,2,2],stats
assert len(first)==4 and len({tuple(x['config']) for x in first})==4
assert first!=other, 'different reservoir seed should change the selected candidate'
assert all(x['config'][2]==1 and x['config'][3]==0 and x['workspace_bytes']<=32*1024*1024 and x['numerical_flags']==0x20200 for x in first)
for env in ('LT_FAKE_MISSING_CONFIG','LT_FAKE_MISSING_CAP','LT_FAKE_UNKNOWN_CHECK','LT_FAKE_DISALLOW_BF16','LT_FAKE_ONLY_HEURISTIC'):
    os.environ[env]='1'
    ctx=build()
    assert not ctx, f'{env} did not fail closed'
    del os.environ[env]
# Read-only mode must report unknown flags and splitK literally; it never runs a matmul.
os.environ['LT_FAKE_DISALLOW_BF16']='1'; os.environ['LT_FAKE_ZERO_SPLIT']='1'
raw=lib.lt_create(16128,24576,4096,4096,1,1,4096,0,32*1024*1024,4,2,9231)
assert raw and lib.lt_count(raw)==2
raw_values=(C.c_int*9)();raw_ws=C.c_size_t();raw_flags=C.c_uint64()
assert lib.lt_raw_metadata(raw,0,raw_values,C.byref(raw_ws),C.byref(raw_flags))==0
assert raw_values[2]==0 and lib.lt_flags_allowed(raw_flags.value)==0
assert lib.lt_run(raw,0,1,1,1,1,1)==-3
assert lib.lt_range_probe(raw,0,1,1,1,1,1)==-2  # production-sized context is not a diagnostic probe
assert lib.lt_metadata(raw,0,raw_values,C.byref(raw_ws),C.byref(raw_flags))!=0
lib.lt_destroy(raw); del os.environ['LT_FAKE_ZERO_SPLIT']
small=lib.lt_create(128,256,4096,4096,1,1,4096,0,32*1024*1024,4,2,9231)
assert small and lib.lt_range_probe(small,0,1,1,1,1,1)==-4  # rejects FP8 flags before launch
lib.lt_destroy(small); del os.environ['LT_FAKE_DISALLOW_BF16']
regular=build(); assert regular and lib.lt_range_probe(regular,0,1,1,1,1,1)==-2
lib.lt_destroy(regular)
os.environ['LT_FAKE_BIG_VALID']='1'
big,big_stats=read_context(9231)
assert big_stats == [2,2,2,1,1392,1150,2,2],big_stats
assert len(big)==4
del os.environ['LT_FAKE_BIG_VALID']
os.environ['LT_FAKE_BADCAP']='1'
assert not build()
assert 'ID=66 custom_max=257 swizzling=1' in lib.lt_error().decode()
del os.environ['LT_FAKE_BADCAP']
assert not lib.lt_create(16128,24576,4096,4096,1,1,4096,0,33*1024*1024,4,1,9231)
assert not lib.lt_create(16128,24576,4096,4096,1,1,4096,0,32*1024*1024,129,1,9231)
print('FAKE ENUM PASS: metadata, dedup, reservoir, workspace, BF16/FP32 flags, unexpected-status failure')
