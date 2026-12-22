#include <cuda_runtime.h>

// Tanh approximation of GELU, applied to each element:
//   y = 0.5 * x * (1 + tanh(k0 * (x + k1 * x^3))),  k0 = sqrt(2 / pi), k1 = 0.044715
__global__ void gelu(const float* __restrict__ X, float* __restrict__ Y, int N) {
    // Your code:
    // 1. Find this thread's element i and check that it exists.
    // 2. Load x once, compute u and then y. Keep every step in float: float literals
    //    (0.5f) and float functions.
    // 3. Write Y[i].
}

extern "C" void solve(const float* X, float* Y, int N) {
    // Your code:
    // 1. Pick a block size (256 threads is a good first choice) and enough blocks for N
    //    threads. Round up.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
