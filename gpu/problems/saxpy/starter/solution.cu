#include <cuda_runtime.h>

__global__ void saxpy_kernel(const float* A, const float* B, float* C, float alpha, int N) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, const float* B, float* C, float alpha, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
