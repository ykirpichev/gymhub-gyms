#include <cuda_runtime.h>

// C has length N - K + 1. C[i] = sum_k A[i + k] * W[k]
__global__ void conv1d_kernel(const float* A, const float* W, float* C, int N, int K) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, const float* W, float* C, int N, int K) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
