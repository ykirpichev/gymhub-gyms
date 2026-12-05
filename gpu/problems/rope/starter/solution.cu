#include <cuda_runtime.h>

// X and Y are T x H x D, cos and sin are T x (D / 2). For i < D / 2, with a = X[t, h, i] and
// b = X[t, h, i + D / 2]:  Y[t, h, i] = a * cos - b * sin,  Y[t, h, i + D / 2] = b * cos + a * sin.
__global__ void rope_kernel(const float* X, const float* cos, const float* sin, float* Y, int T,
                            int H, int D) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, const float* cos, const float* sin, float* Y, int T, int H,
                      int D) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
