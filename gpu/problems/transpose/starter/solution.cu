#include <cuda_runtime.h>

// A is row-major M x N. C is row-major N x M.
__global__ void transpose_kernel(const float* A, float* C, int M, int N) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, float* C, int M, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
