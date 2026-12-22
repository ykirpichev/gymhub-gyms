#include <cuda_runtime.h>

// C has length N - K + 1. C[i] = sum_k A[i + k] * W[k]
__global__ void conv1d_kernel(const float* A, const float* W, float* C, int N, int K) {
    // Your code:
    // 1. Give this thread one output position i. How many positions are there?
    // 2. Add up the K products of the window that starts at A[i], in a local variable.
    // 3. Write C[i] once.
    // When it passes, think about how a block could load each value of A only once.
}

extern "C" void solve(const float* A, const float* W, float* C, int N, int K) {
    // Your code:
    // 1. Pick a block size (256 threads is a good first choice) and enough blocks for N
    //    - K + 1 threads. Round up.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
