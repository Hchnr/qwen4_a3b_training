/* Diagnostic only: observe successful cuBLASLt SM target descriptors.
 * Does not alter the descriptor, computation, or return status. */
#define _GNU_SOURCE
#include <cublasLt.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef cublasStatus_t (*set_attr_fn)(cublasLtMatmulDesc_t,
                                    cublasLtMatmulDescAttributes_t,
                                    const void *, size_t);

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t desc,
                                              cublasLtMatmulDescAttributes_t attr,
                                              const void *buf, size_t size) {
  static set_attr_fn real_fn;
  if (!real_fn) real_fn = (set_attr_fn)dlsym(RTLD_NEXT, "cublasLtMatmulDescSetAttribute");
  if (!real_fn) { fprintf(stderr, "SM_TARGET_GATE intercept_missing\n"); abort(); }
  cublasStatus_t rc = real_fn(desc, attr, buf, size);
  if (rc == CUBLAS_STATUS_SUCCESS && attr == CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET) {
    if (!buf || size != sizeof(int)) { fprintf(stderr, "SM_TARGET_GATE bad_target\n"); abort(); }
    const char *rank = getenv("RANK");
    fprintf(stderr, "SM_TARGET_GATE rank=%s value=%d\n", rank ? rank : "unset", *(const int *)buf);
    fflush(stderr);
  }
  return rc;
}
