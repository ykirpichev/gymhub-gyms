// GPU_GYM_STARTER
#include <cuda_runtime.h>

// A (NA values) and B (NB values) are sorted ascending. Write all NA + NB values to C, sorted ascending.
__global__ void merge_kernel(const float* A, const float* B, float* C, int NA, int NB) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;  // one thread per chunk of outputs
    if (t < NA + NB) {
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int NA, int NB) {
    int threads = 256;
    int blocks = (NA + NB + threads - 1) / threads;
    merge_kernel<<<blocks, threads>>>(A, B, C, NA, NB);
    cudaDeviceSynchronize();
}
