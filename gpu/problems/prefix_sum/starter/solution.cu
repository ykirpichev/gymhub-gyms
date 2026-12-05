#include <cuda_runtime.h>

// Inclusive scan: B[i] = A[0] + ... + A[i].
__global__ void scan_kernel(const float* A, float* B, int N) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, float* B, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
