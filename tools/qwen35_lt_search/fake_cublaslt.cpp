// CPU-only symbol interposer for exercising the enumerator. Never use on GPU.
#include <cublasLt.h>
#include <cstdlib>
#include <cstring>
#include <algorithm>
static bool enabled(const char *s) { return std::getenv(s)!=nullptr; }
static uint32_t get(const cublasLtMatmulAlgo_t *a,int i) {
  return i<7 ? uint32_t(a->data[i]) : uint32_t((a->data[7] >> ((i-7)*16))&0xffff);
}
static void put(cublasLtMatmulAlgo_t *a,int i,uint32_t v) {
  if(i<7) a->data[i]=v; else { int sh=(i-7)*16; a->data[7]=(a->data[7]&~(uint64_t(0xffff)<<sh)) | (uint64_t(v&0xffff)<<sh); }
}
extern "C" {
cublasStatus_t cublasLtCreate(cublasLtHandle_t *p) { *p=reinterpret_cast<cublasLtHandle_t>(1); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtDestroy(cublasLtHandle_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *p,cublasComputeType_t,cudaDataType_t) { *p=reinterpret_cast<cublasLtMatmulDesc_t>(2); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t,cublasLtMatmulDescAttributes_t,const void*,size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *p,cudaDataType,uint64_t,uint64_t,int64_t) { *p=reinterpret_cast<cublasLtMatrixLayout_t>(3); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *p) { *p=reinterpret_cast<cublasLtMatmulPreference_t>(4); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t,cublasLtMatmulPreferenceAttributes_t,const void*,size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t *a,cublasLtMatmulAlgoConfigAttributes_t attr,void *buf,size_t len,size_t *written) {
  int i=int(attr); size_t expected=i<7 ? 4 : 2; if(i<0 || i>8 || len!=expected || !buf || !written || enabled("LT_FAKE_MISSING_CONFIG")) return CUBLAS_STATUS_INVALID_VALUE;
  uint32_t v=get(a,i); std::memcpy(buf,&v,expected); *written=expected; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoConfigSetAttribute(cublasLtMatmulAlgo_t *a,cublasLtMatmulAlgoConfigAttributes_t attr,const void *buf,size_t len) {
  if(len!=4 || !buf || int(attr)<0 || int(attr)>6) return CUBLAS_STATUS_INVALID_VALUE;
  uint32_t v;std::memcpy(&v,buf,4);put(a,int(attr),v);return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoCapGetAttribute(const cublasLtMatmulAlgo_t *a,cublasLtMatmulAlgoCapAttributes_t attr,void *buf,size_t len,size_t *written) {
  if(!written || enabled("LT_FAKE_MISSING_CAP")) return CUBLAS_STATUS_NOT_SUPPORTED;
  uint32_t vec[3]={10,11,12}; int32_t v=1; uint64_t flags=CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F | CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF;
  if(get(a,0)==77 || enabled("LT_FAKE_DISALLOW_BF16")) flags=CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F | CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E4M3;
  const void *data=&v;size_t n=4;
  if(attr==CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS) { data=&flags;n=8; }
  else if(attr==CUBLASLT_ALGO_CAP_TILE_IDS) { data=vec;n=enabled("LT_FAKE_ONLY_HEURISTIC") ? 8 : 12; }
  else if(attr==CUBLASLT_ALGO_CAP_STAGES_IDS) { vec[0]=2;vec[1]=3;data=vec;n=enabled("LT_FAKE_ONLY_HEURISTIC") ? 4 : 8; }
  else if(attr==CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX || attr==CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT) { if(enabled("LT_FAKE_ONLY_HEURISTIC")) v=0; if(enabled("LT_FAKE_BIG_VALID") && attr==CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX) v=115; if(enabled("LT_FAKE_BADCAP") && attr==CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX) v=257; }
  else return CUBLAS_STATUS_INVALID_VALUE;
  *written=n;if(!buf && len==0) return CUBLAS_STATUS_SUCCESS;if(len!=n) return CUBLAS_STATUS_INVALID_VALUE;
  std::memcpy(buf,data,n);return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoGetIds(cublasLtHandle_t,cublasComputeType_t,cudaDataType_t,cudaDataType_t,cudaDataType_t,cudaDataType_t,cudaDataType_t,int n,int *ids,int *count) {
  if(n<2)return CUBLAS_STATUS_INVALID_VALUE;ids[0]=66;ids[1]=77;*count=2;return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoInit(cublasLtHandle_t,cublasComputeType_t,cudaDataType_t,cudaDataType_t,cudaDataType_t,cudaDataType_t,cudaDataType_t,int id,cublasLtMatmulAlgo_t *a) {
  std::memset(a,0,sizeof(*a));put(a,0,id);put(a,2,1);return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t,cublasLtMatmulDesc_t,cublasLtMatrixLayout_t,cublasLtMatrixLayout_t,cublasLtMatrixLayout_t,cublasLtMatrixLayout_t,const cublasLtMatmulAlgo_t *a,cublasLtMatmulHeuristicResult_t *r) {
  if(enabled("LT_FAKE_UNKNOWN_CHECK")) return CUBLAS_STATUS_INTERNAL_ERROR;
  if(get(a,1)==12 && get(a,6)==3) return CUBLAS_STATUS_NOT_SUPPORTED;
  std::memset(r,0,sizeof(*r));r->state=CUBLAS_STATUS_SUCCESS;r->workspaceSize=get(a,5)==1 ? size_t(48)*1024*1024 : 0;return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t,cublasLtMatmulDesc_t,cublasLtMatrixLayout_t,cublasLtMatrixLayout_t,cublasLtMatrixLayout_t,cublasLtMatrixLayout_t,cublasLtMatmulPreference_t,int n,cublasLtMatmulHeuristicResult_t *r,int *count) {
  if(n<2)return CUBLAS_STATUS_INVALID_VALUE;std::memset(r,0,2*sizeof(*r));
  for(int i=0;i<2;i++){put(&r[i].algo,0,66);put(&r[i].algo,1,10+i);put(&r[i].algo,2,enabled("LT_FAKE_ZERO_SPLIT") ? 0 : 1);put(&r[i].algo,6,2);r[i].state=CUBLAS_STATUS_SUCCESS;}
  *count=2;return CUBLAS_STATUS_SUCCESS;
}
}
