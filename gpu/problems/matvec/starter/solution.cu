#include <cuda_runtime.h>

// A is row-major M x K. y[r] = sum over k of A[r * K + k] * x[k].
__global__ void matvec_kernel(const float* A, const float* x, float* y, int M, int K) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, const float* x, float* y, int M, int K) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
