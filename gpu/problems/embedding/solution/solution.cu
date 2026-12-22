#include <cuda_runtime.h>
__global__ void embedding_kernel(const float* ids, const float* table, float* out, int D) {
    int i = blockIdx.x;
    const float* src = table + (size_t)(int)ids[i] * D;
    float* dst = out + (size_t)i * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

extern "C" void solve(const float* ids, const float* table, float* out, int N, int V, int D) {
    embedding_kernel<<<N, 128>>>(ids, table, out, D);
    cudaDeviceSynchronize();
}
