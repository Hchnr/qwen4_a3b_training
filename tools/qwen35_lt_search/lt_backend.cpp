// Narrow cuBLASLt heuristic benchmark backend. No runtime compilation and no GPU allocation.
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

struct Context {
  cublasLtHandle_t h{}; cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{}, b{}, c{};
  cublasLtMatmulPreference_t pref{};
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
  size_t workspace{};
  ~Context() { if(pref) cublasLtMatmulPreferenceDestroy(pref); if(c) cublasLtMatrixLayoutDestroy(c);
    if(b) cublasLtMatrixLayoutDestroy(b); if(a) cublasLtMatrixLayoutDestroy(a);
    if(op) cublasLtMatmulDescDestroy(op); if(h) cublasLtDestroy(h); }
};
static thread_local char error_msg[512];
#define CHECK(x) do { auto s=(x); if(s != CUBLAS_STATUS_SUCCESS) { \
  std::snprintf(error_msg,sizeof(error_msg),"%s failed (%d) line %d", #x, int(s), __LINE__); return nullptr; } } while(0)
extern "C" const char *lt_error() { return error_msg; }
extern "C" size_t lt_version() { return cublasLtGetVersion(); }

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
                            int64_t rrs,int64_t rcs,int output_fp32,size_t workspace,int requested) {
  error_msg[0]=0;
  int64_t layout[8]{};
  if(lt_layout(m,n,k,lrs,lcs,rrs,rcs,layout) || requested<1 || requested>512 || workspace>size_t(512)*1024*1024) {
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
  c->workspace=workspace; std::vector<cublasLtMatmulHeuristicResult_t> raw(requested); int count=0;
  if(!ok(cublasLtMatmulAlgoGetHeuristic(c->h,c->op,c->a,c->b,c->c,c->c,c->pref,requested,raw.data(),&count))) return fail("heuristic search failed");
  for(int i=0;i<count;i++) {
    if(raw[i].state!=CUBLAS_STATUS_SUCCESS || raw[i].workspaceSize>workspace) continue;
    cublasLtMatmulHeuristicResult_t checked{};
    if(!ok(cublasLtMatmulAlgoCheck(c->h,c->op,c->a,c->b,c->c,c->c,&raw[i].algo,&checked)) ||
       checked.state!=CUBLAS_STATUS_SUCCESS || checked.workspaceSize>workspace) continue;
    c->algos.push_back(raw[i]);
  }
  if(c->algos.empty()) return fail("no checked legal algorithms");
  return c;
}
extern "C" int lt_count(void *p) { return p ? int(static_cast<Context*>(p)->algos.size()) : -1; }
// Fetch all identifiers. Invalid/unsupported attributes are an error, never a default.
extern "C" int lt_metadata(void *p,int i,int *values,size_t *ws) {
  if(!p || !values || !ws) return -1; auto *c=static_cast<Context*>(p);
  if(i<0 || size_t(i)>=c->algos.size()) return -2;
  for(int attr=0;attr<7;attr++) { size_t written=0; int v=-1;
    if(cublasLtMatmulAlgoConfigGetAttribute(&c->algos[i].algo,static_cast<cublasLtMatmulAlgoConfigAttributes_t>(attr),&v,sizeof(v),&written)!=CUBLAS_STATUS_SUCCESS || written!=sizeof(v)) return -3;
    values[attr]=v; }
  *ws=c->algos[i].workspaceSize; return 0;
}
extern "C" int lt_run(void *p,int i,void *left,void *right,void *out,void *workspace,void *stream) {
  if(!p || !left || !right || !out) return -1; auto *c=static_cast<Context*>(p);
  if(i<0 || size_t(i)>=c->algos.size() || (c->workspace && !workspace)) return -2;
  float alpha=1.f,beta=0.f;
  return int(cublasLtMatmul(c->h,c->op,&alpha,right,c->a,left,c->b,&beta,out,c->c,out,c->c,
                           &c->algos[i].algo,workspace,c->workspace,reinterpret_cast<cudaStream_t>(stream)));
}
extern "C" void lt_destroy(void *p) { delete static_cast<Context*>(p); }
