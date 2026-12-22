#include <cuda_runtime.h>

// X and Y are T x H x D, cos and sin are T x (D / 2). For i < D / 2, with a = X[t, h, i] and
// b = X[t, h, i + D / 2]:  Y[t, h, i] = a * cos - b * sin,  Y[t, h, i + D / 2] = b * cos + a * sin.
__global__ void rope_kernel(const float* X, const float* cos, const float* sin, float* Y, int T,
                            int H, int D) {
    // Your code:
    // 1. Give this thread one pair: a token t, a head h and a pair number i < D / 2.
    //    Check that it exists.
    // 2. Load the pair's two numbers, and the cosine and sine for (t, i). All heads of
    //    a token share them.
    // 3. Write both rotated numbers.
}

extern "C" void solve(const float* X, const float* cos, const float* sin, float* Y, int T, int H,
                      int D) {
    // Your code:
    // 1. Pick a block size (256 threads is a good first choice) and enough blocks for T
    //    * H * (D / 2) pairs. Round up.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
