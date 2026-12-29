// Build this standalone gate helper with CUDA 13.2 headers and libcudart.
#include <cuda_runtime_api.h>

extern "C" int peer_batch_memcpy(
    void* const* destinations, const void* const* sources,
    const size_t* sizes, size_t count, cudaStream_t stream) {
  // The addresses in a batch must be independent. The publish barrier and
  // subsequent stream event delimit GPU access to the source and destination.
  cudaMemcpyAttributes attributes{};
  attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  size_t attribute_index = 0;
  return cudaMemcpyBatchAsync(
      destinations, sources, sizes, count, &attributes, &attribute_index, 1, stream);
}

extern "C" const char* peer_batch_error(int error) {
  return cudaGetErrorString(static_cast<cudaError_t>(error));
}
