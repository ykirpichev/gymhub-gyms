#include <cuda_runtime.h>

// X is T x K, W is E x K x N, Y is T x N, all row-major. expert holds whole numbers in [0, E)
// stored as floats. Y[t, n] = sum_k X[t, k] * W[expert[t], k, n].
__global__ void moe_matmul_kernel(const float* X, const float* expert, const float* W, float* Y,
                                  int T, int E, int K, int N) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, const float* expert, const float* W, float* Y, int T, int E,
                      int K, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
