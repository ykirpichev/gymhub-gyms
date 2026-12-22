#include <cuda_runtime.h>

__global__ void relu_kernel(const float* A, float* C, int N) {
    // Your code:
    // 1. Find this thread's element i and check that it exists.
    // 2. Write A[i] if it is positive, otherwise 0. Look for a way to do it without an
    //    if.
}

extern "C" void solve(const float* A, float* C, int N) {
    // Your code:
    // 1. Pick a block size (256 threads is a good first choice) and enough blocks for N
    //    threads. Round up.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
