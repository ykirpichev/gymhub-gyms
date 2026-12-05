#include <cuda_runtime.h>

// X is N x C x H x W and Y is N x H x W x C, both flat and row-major.
// Y[((n * H + h) * W + w) * C + c] = X[((n * C + c) * H + h) * W + w]
__global__ void nchw_to_nhwc_kernel(const float* X, float* Y, int N, int C, int H, int W) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, float* Y, int N, int C, int H, int W) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
