#include <cuda_runtime.h>

// Y = the elements of X that are > 0, in order, followed by zeros. count[0] = how many were kept.
// count is a device pointer: write it from a kernel or with cudaMemcpy.
__global__ void scatter_kernel(const float* X, float* Y, const int* block_offset, int N) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, float* Y, int* count, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
