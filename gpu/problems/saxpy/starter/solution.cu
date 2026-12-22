#include <cuda_runtime.h>

__global__ void saxpy_kernel(const float* A, const float* B, float* C, float alpha, int N) {
    // Your code:
    // 1. Find this thread's element i and check that it exists.
    // 2. Multiply and add in one expression, and write C[i]. alpha is a plain number,
    //    the same for every thread.
}

extern "C" void solve(const float* A, const float* B, float* C, float alpha, int N) {
    // Your code:
    // 1. Pick a block size (256 threads is a good first choice) and enough blocks for N
    //    threads. Round up.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
