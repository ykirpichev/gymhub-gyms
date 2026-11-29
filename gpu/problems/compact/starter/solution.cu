// GPU_GYM_STARTER
#include <cuda_runtime.h>

// Y = the elements of X that are > 0, in order, followed by zeros. count[0] = how many were kept.
// count is a device pointer: write it from a kernel or with cudaMemcpy.
// You can allocate scratch memory with cudaMalloc and launch as many kernels as you like.
__global__ void scatter_kernel(const float* X, float* Y, const int* block_offset, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
    }
}

extern "C" void solve(const float* X, float* Y, int* count, int N) {
    cudaDeviceSynchronize();
}
