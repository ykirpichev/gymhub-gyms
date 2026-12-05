#include <cuda_runtime.h>

// B[i] = A[N - 1 - i]. A is not changed.
__global__ void reverse_kernel(const float* A, float* B, int N) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, float* B, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
