// Narrow cuBLASLt heuristic benchmark backend. No runtime compilation and no GPU allocation.
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <array>
#include <random>
#include <set>
#include <vector>

struct Context {
  cublasLtHandle_t h{}; cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{}, b{}, c{};
  cublasLtMatmulPreference_t pref{};
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
  size_t workspace{}; int64_t stats[8]{}; bool diagnostic_only=false; bool range_probe_allowed=false;
  ~Context() { if(pref) cublasLtMatmulPreferenceDestroy(pref); if(c) cublasLtMatrixLayoutDestroy(c);
    if(b) cublasLtMatrixLayoutDestroy(b); if(a) cublasLtMatrixLayoutDestroy(a);
    if(op) cublasLtMatmulDescDestroy(op); if(h) cublasLtDestroy(h); }
};
static thread_local char error_msg[512];
#define CHECK(x) do { auto s=(x); if(s != CUBLAS_STATUS_SUCCESS) { \
  std::snprintf(error_msg,sizeof(error_msg),"%s failed (%d) line %d", #x, int(s), __LINE__); return nullptr; } } while(0)
extern "C" const char *lt_error() { return error_msg; }
extern "C" size_t lt_version() { return cublasLtGetVersion(); }

template <class T> struct Reservoir {
  size_t capacity; uint64_t seen=0; std::mt19937_64 rng; std::vector<T> data;
  Reservoir(size_t n,uint64_t seed):capacity(n),rng(seed) {}
  void consider(const T &v) { ++seen; if(data.size()<capacity) data.push_back(v);
    else if(capacity) { uint64_t j=rng()%seen; if(j<capacity) data[j]=v; } }
};
extern "C" int lt_reservoir_test(int total,int cap,uint64_t seed,int *out) {
  if(!out || total<0 || cap<1 || cap>128 || total<cap || total>200000) return -1;
  Reservoir<int> sample(cap,seed); for(int i=0;i<total;i++) sample.consider(i);
  for(int i=0;i<cap;i++) out[i]=sample.data[i]; return 0;
}
static bool algo_key(const cublasLtMatmulAlgo_t &a,std::array<int32_t,9> *key) {
  for(int attr=0;attr<9;attr++) {
    size_t written=0;
    if(attr<7) {
      int32_t v=-1;
      if(cublasLtMatmulAlgoConfigGetAttribute(&a,static_cast<cublasLtMatmulAlgoConfigAttributes_t>(attr),&v,sizeof(v),&written)!=CUBLAS_STATUS_SUCCESS || written!=sizeof(v)) return false;
      (*key)[attr]=v;
    } else {
      uint16_t v=0;
      if(cublasLtMatmulAlgoConfigGetAttribute(&a,static_cast<cublasLtMatmulAlgoConfigAttributes_t>(attr),&v,sizeof(v),&written)!=CUBLAS_STATUS_SUCCESS || written!=sizeof(v)) return false;
      (*key)[attr]=v;
    }
  }
  return true;
}
extern "C" int lt_unique_test(const int32_t *values,int rows) {
  if(!values || rows<0 || rows>512) return -1;
  std::set<std::array<int32_t,9>> seen;
  for(int i=0;i<rows;i++) { std::array<int32_t,9> k{}; std::memcpy(k.data(),values+9*i,sizeof(k)); seen.insert(k); }
  return int(seen.size());
}
static bool numerical_flags(const cublasLtMatmulAlgo_t &a,uint64_t *flags) {
  size_t written=0; *flags=0;
  return cublasLtMatmulAlgoCapGetAttribute(&a,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
      flags,sizeof(*flags),&written)==CUBLAS_STATUS_SUCCESS && written==sizeof(*flags);
}
static bool bf16_fp32_flags(uint64_t f) {
  return (f & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK)==CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F &&
         (f & CUBLASLT_NUMERICAL_IMPL_FLAGS_OP_INPUT_TYPE_MASK)==CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF;
}
extern "C" int lt_flags_allowed(uint64_t f) { return bf16_fp32_flags(f) ? 1 : 0; }
static bool query_vector(const cublasLtMatmulAlgo_t &a,cublasLtMatmulAlgoCapAttributes_t attr,std::vector<uint32_t> *v) {
  size_t bytes=0, written=0;
  if(cublasLtMatmulAlgoCapGetAttribute(&a,attr,nullptr,0,&bytes)!=CUBLAS_STATUS_SUCCESS || bytes%sizeof(uint32_t) || bytes>4096) return false;
  if(!bytes) { v->push_back(0); return true; }
  v->resize(bytes/sizeof(uint32_t));
  return cublasLtMatmulAlgoCapGetAttribute(&a,attr,v->data(),bytes,&written)==CUBLAS_STATUS_SUCCESS && written==bytes;
}
static bool query_int(const cublasLtMatmulAlgo_t &a,cublasLtMatmulAlgoCapAttributes_t attr,int32_t *v) {
  size_t written=0; *v=-1;
  return cublasLtMatmulAlgoCapGetAttribute(&a,attr,v,sizeof(*v),&written)==CUBLAS_STATUS_SUCCESS && written==sizeof(*v);
}
// 1 means set, 0 means known unsupported configuration, -1 means unexpected error.
static int set_config(cublasLtMatmulAlgo_t *a,cublasLtMatmulAlgoConfigAttributes_t attr,uint32_t value) {
  auto status=cublasLtMatmulAlgoConfigSetAttribute(a,attr,&value,sizeof(value));
  if(status==CUBLAS_STATUS_SUCCESS) return 1;
  if(status==CUBLAS_STATUS_INVALID_VALUE || status==CUBLAS_STATUS_NOT_SUPPORTED || status==CUBLAS_STATUS_ARCH_MISMATCH) return 0;
  return -1;
}


// Pure CPU layout planner: [transA, rowsA, colsA, ldA, transB, rowsB, colsB, ldB].
extern "C" int lt_layout(int64_t m,int64_t n,int64_t k,int64_t lrs,int64_t lcs,
                         int64_t rrs,int64_t rcs,int64_t *v) {
  if(!v || m<=1 || n<=1 || k<=1 || !((lrs==1) != (lcs==1)) ||
     !((rrs==1) != (rcs==1)) || (lcs==1 ? lrs<k : lcs<m) ||
     (rcs==1 ? rrs<n : rcs<k)) return -1;
  v[0]=rcs==1?CUBLAS_OP_N:CUBLAS_OP_T; v[1]=v[0]==CUBLAS_OP_N?n:k;
  v[2]=v[0]==CUBLAS_OP_N?k:n; v[3]=v[0]==CUBLAS_OP_N?rrs:rcs;
  v[4]=lcs==1?CUBLAS_OP_N:CUBLAS_OP_T; v[5]=v[4]==CUBLAS_OP_N?k:m;
  v[6]=v[4]==CUBLAS_OP_N?m:k; v[7]=v[4]==CUBLAS_OP_N?lrs:lcs;
  return 0;
}
// Python output is row-major MxN. cuBLASLt calculates C^T = right^T @ left^T.
// strides are those of the logical PyTorch input matrices.
extern "C" void *lt_create(int64_t m,int64_t n,int64_t k,int64_t lrs,int64_t lcs,
                            int64_t rrs,int64_t rcs,int output_fp32,size_t workspace,int requested,int enumerate_ids,uint64_t seed) {
  error_msg[0]=0;
  int64_t layout[8]{};
  if(lt_layout(m,n,k,lrs,lcs,rrs,rcs,layout) || (output_fp32!=0 && output_fp32!=1) ||
     (enumerate_ids!=0 && enumerate_ids!=1 && enumerate_ids!=2) || requested<1 || requested>512 || workspace>size_t(512)*1024*1024 ||
     (enumerate_ids && (requested>128 || workspace>size_t(32)*1024*1024))) {
    std::snprintf(error_msg,sizeof(error_msg),"invalid dimensions, strides or limits"); return nullptr;
  }
  Context *c=new(std::nothrow) Context(); if(!c) return nullptr;
  auto fail=[&](const char *msg) -> void* { std::snprintf(error_msg,sizeof(error_msg),"%s",msg); delete c; return nullptr; };
  // Attribute errors must not leak descriptors.
  auto ok=[&](cublasStatus_t s){return s==CUBLAS_STATUS_SUCCESS;};
  if(!ok(cublasLtCreate(&c->h)) || !ok(cublasLtMatmulDescCreate(&c->op,CUBLAS_COMPUTE_32F,CUDA_R_32F))) return fail("create handle/operation failed");
  cublasOperation_t ta=static_cast<cublasOperation_t>(layout[0]);
  cublasOperation_t tb=static_cast<cublasOperation_t>(layout[4]);
  if(!ok(cublasLtMatmulDescSetAttribute(c->op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta))) ||
     !ok(cublasLtMatmulDescSetAttribute(c->op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)))) return fail("set transposition failed");
  // right^T: logical n x k; left^T: logical k x m.
  if(!ok(cublasLtMatrixLayoutCreate(&c->a,CUDA_R_16BF,layout[1],layout[2],layout[3])) ||
     !ok(cublasLtMatrixLayoutCreate(&c->b,CUDA_R_16BF,layout[5],layout[6],layout[7])) ||
     !ok(cublasLtMatrixLayoutCreate(&c->c,output_fp32?CUDA_R_32F:CUDA_R_16BF,n,m,n))) return fail("create layout failed");
  if(!ok(cublasLtMatmulPreferenceCreate(&c->pref)) ||
     !ok(cublasLtMatmulPreferenceSetAttribute(c->pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)))) return fail("set workspace failed");
  c->workspace=workspace; c->diagnostic_only=(enumerate_ids==2);
  c->range_probe_allowed=(enumerate_ids==2 && !output_fp32 && m<=1024 && n<=4096 && k==4096 &&
                          lrs==k && lcs==1 && rrs==1 && rcs==k && workspace<=size_t(32)*1024*1024);
  std::vector<cublasLtMatmulHeuristicResult_t> raw(requested); int count=0;
  if(!ok(cublasLtMatmulAlgoGetHeuristic(c->h,c->op,c->a,c->b,c->c,c->c,c->pref,requested,raw.data(),&count))) return fail("heuristic search failed");
  c->stats[0]=count;
  std::set<std::array<int32_t,9>> seen;
  for(int i=0;i<count;i++) {
    if(raw[i].state!=CUBLAS_STATUS_SUCCESS || raw[i].workspaceSize>workspace) continue;
    cublasLtMatmulHeuristicResult_t checked{};
    auto status=cublasLtMatmulAlgoCheck(c->h,c->op,c->a,c->b,c->c,c->c,&raw[i].algo,&checked);
    if(status==CUBLAS_STATUS_INVALID_VALUE || status==CUBLAS_STATUS_NOT_SUPPORTED || status==CUBLAS_STATUS_ARCH_MISMATCH) continue;
    if(!ok(status)) return fail("unknown heuristic algorithm check failure");
    if(checked.state==CUBLAS_STATUS_INVALID_VALUE || checked.state==CUBLAS_STATUS_NOT_SUPPORTED || checked.state==CUBLAS_STATUS_ARCH_MISMATCH) continue;
    if(checked.state!=CUBLAS_STATUS_SUCCESS) return fail("unknown heuristic algorithm result state");
    if(checked.workspaceSize>workspace) continue;
    uint64_t flags=0; if(!numerical_flags(raw[i].algo,&flags)) return fail("heuristic numerical flags unavailable");
    if(enumerate_ids!=2 && !bf16_fp32_flags(flags)) continue;
    std::array<int32_t,9> key{}; if(!algo_key(raw[i].algo,&key)) return fail("heuristic configuration metadata unavailable");
    if(enumerate_ids==1 && (key[2]!=1 || key[3]!=CUBLASLT_REDUCTION_SCHEME_NONE)) continue;
    if(!seen.insert(key).second) { ++c->stats[6]; continue; }
    c->algos.push_back(raw[i]);
  }
  c->stats[1]=c->algos.size();
  if(enumerate_ids==1) {
    int ids[512]{}, id_count=0; cudaDataType_t ctype=output_fp32?CUDA_R_32F:CUDA_R_16BF;
    if(!ok(cublasLtMatmulAlgoGetIds(c->h,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16BF,CUDA_R_16BF,ctype,ctype,512,ids,&id_count))) return fail("algorithm ID query failed");
    if(id_count<=0 || id_count>=512) return fail("empty or truncated algorithm ID list");
    c->stats[2]=id_count;
    Reservoir<cublasLtMatmulHeuristicResult_t> sample(requested-c->algos.size(),seed);
    for(int index=0;index<id_count;index++) {
      cublasLtMatmulAlgo_t base{};
      auto init=cublasLtMatmulAlgoInit(c->h,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16BF,CUDA_R_16BF,ctype,ctype,ids[index],&base);
      if(init==CUBLAS_STATUS_NOT_SUPPORTED) { ++c->stats[3]; continue; }
      if(!ok(init)) return fail("unknown algorithm initialization failure");
      uint64_t flags=0; if(!numerical_flags(base,&flags)) return fail("algorithm numerical flags unavailable");
      if(!bf16_fp32_flags(flags)) { ++c->stats[3]; continue; }
      std::vector<uint32_t> tiles,stages; int32_t custom_max=0,swizzling=0;
      if(!query_vector(base,CUBLASLT_ALGO_CAP_TILE_IDS,&tiles) || !query_vector(base,CUBLASLT_ALGO_CAP_STAGES_IDS,&stages) ||
         !query_int(base,CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX,&custom_max) || !query_int(base,CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT,&swizzling)) return fail("algorithm capability metadata unavailable");
      if(custom_max<0 || custom_max>256 || swizzling<0 || swizzling>1) {
        char detail[256]; std::snprintf(detail,sizeof(detail),"unrecognized algorithm capability: ID=%d custom_max=%d swizzling=%d",ids[index],custom_max,swizzling);
        return fail(detail);
      }
      for(uint32_t tile:tiles) for(uint32_t stage:stages) for(int custom=0;custom<=custom_max;custom++) for(int sw=0;sw<=swizzling;sw++) {
        if(++c->stats[4]>200000) return fail("algorithm combination limit exceeded");
        cublasLtMatmulAlgo_t algo=base;
        int settings[]={set_config(&algo,CUBLASLT_ALGO_CONFIG_TILE_ID,tile),
                        set_config(&algo,CUBLASLT_ALGO_CONFIG_STAGES_ID,stage),
                        set_config(&algo,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,custom),
                        set_config(&algo,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,sw),
                        set_config(&algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,1),
                        set_config(&algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_REDUCTION_SCHEME_NONE)};
        bool valid=true; for(int setting:settings) { if(setting<0) return fail("unknown algorithm configuration failure"); if(setting==0) valid=false; }
        if(!valid) continue;
        cublasLtMatmulHeuristicResult_t checked{};
        auto status=cublasLtMatmulAlgoCheck(c->h,c->op,c->a,c->b,c->c,c->c,&algo,&checked);
        if(status==CUBLAS_STATUS_INVALID_VALUE || status==CUBLAS_STATUS_NOT_SUPPORTED || status==CUBLAS_STATUS_ARCH_MISMATCH) continue;
        if(!ok(status)) return fail("unknown algorithm check failure");
        if(checked.state==CUBLAS_STATUS_INVALID_VALUE || checked.state==CUBLAS_STATUS_NOT_SUPPORTED || checked.state==CUBLAS_STATUS_ARCH_MISMATCH) continue;
        if(checked.state!=CUBLAS_STATUS_SUCCESS) return fail("unknown algorithm result state");
        if(checked.workspaceSize>workspace) continue;
        ++c->stats[5];
        std::array<int32_t,9> key{}; if(!algo_key(algo,&key)) return fail("algorithm configuration metadata unavailable");
        if(key[2]!=1 || key[3]!=CUBLASLT_REDUCTION_SCHEME_NONE) return fail("algorithm split-K/reduction mismatch");
        if(!seen.insert(key).second) { ++c->stats[6]; continue; }
        checked.algo=algo; sample.consider(checked);
      }
    }
    c->stats[7]=sample.data.size();
    if(sample.data.empty()) return fail("no new legal non-heuristic candidates selected");
    for(const auto &x:sample.data) c->algos.push_back(x);
  }
  if(c->algos.empty()) return fail("no checked legal algorithms");
  return c;
}
extern "C" int lt_stats(void *p,int64_t *out) { if(!p || !out) return -1; std::memcpy(out,static_cast<Context*>(p)->stats,sizeof(Context::stats)); return 0; }
extern "C" int lt_count(void *p) { return p ? int(static_cast<Context*>(p)->algos.size()) : -1; }
// Fetch all identifiers. Invalid/unsupported attributes are an error, never a default.
extern "C" int lt_metadata(void *p,int i,int *values,size_t *ws,uint64_t *flags) {
  if(!p || !values || !ws || !flags) return -1; auto *c=static_cast<Context*>(p);
  if(i<0 || size_t(i)>=c->algos.size()) return -2;
  std::array<int32_t,9> key{}; if(!algo_key(c->algos[i].algo,&key)) return -3;
  for(int attr=0;attr<9;attr++) values[attr]=key[attr];
  *ws=c->algos[i].workspaceSize; if(!numerical_flags(c->algos[i].algo,flags) || !bf16_fp32_flags(*flags)) return -4; return 0;
}
// Capability-only path: return actual flags even when unsupported for scoring.
extern "C" int lt_raw_metadata(void *p,int i,int *values,size_t *ws,uint64_t *flags) {
  if(!p || !values || !ws || !flags) return -1; auto *c=static_cast<Context*>(p);
  if(i<0 || size_t(i)>=c->algos.size()) return -2;
  std::array<int32_t,9> key{}; if(!algo_key(c->algos[i].algo,&key)) return -3;
  for(int attr=0;attr<9;attr++) values[attr]=key[attr];
  *ws=c->algos[i].workspaceSize; return numerical_flags(c->algos[i].algo,flags) ? 0 : -4;
}
extern "C" int lt_run(void *p,int i,void *left,void *right,void *out,void *workspace,void *stream) {
  if(!p || !left || !right || !out) return -1; auto *c=static_cast<Context*>(p);
  if(c->diagnostic_only) return -3;
  if(i<0 || size_t(i)>=c->algos.size() || (c->workspace && !workspace)) return -2;
  float alpha=1.f,beta=0.f;
  return int(cublasLtMatmul(c->h,c->op,&alpha,right,c->a,left,c->b,&beta,out,c->c,out,c->c,
                           &c->algos[i].algo,workspace,c->workspace,reinterpret_cast<cudaStream_t>(stream)));
}
// Numeric-only ID66 diagnostic: no timing API, shape-limited and explicitly
// inaccessible to the normal scoring path. The caller must supply synthetic BF16.
extern "C" int lt_range_probe(void *p,int i,void *left,void *right,void *out,void *workspace,void *stream) {
  if(!p || !left || !right || !out) return -1; auto *c=static_cast<Context*>(p);
  if(!c->diagnostic_only || !c->range_probe_allowed || i<0 || size_t(i)>=c->algos.size() || (c->workspace && !workspace)) return -2;
  std::array<int32_t,9> key{}; uint64_t flags=0;
  if(!algo_key(c->algos[i].algo,&key) || !numerical_flags(c->algos[i].algo,&flags)) return -3;
  // ID66 and this exact BF16-descriptor / reported-FP16-input metadata only.
  if(key[0]!=66 || key[2]!=1 || key[3]!=CUBLASLT_REDUCTION_SCHEME_NONE || flags!=0x10202) return -4;
  float alpha=1.f,beta=0.f;
  return int(cublasLtMatmul(c->h,c->op,&alpha,right,c->a,left,c->b,&beta,out,c->c,out,c->c,
                           &c->algos[i].algo,workspace,c->workspace,reinterpret_cast<cudaStream_t>(stream)));
}
extern "C" void lt_destroy(void *p) { delete static_cast<Context*>(p); }
