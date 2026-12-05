#include <cuda_runtime.h>

// X and Y are row-major rows x cols. Y[r, c] = X[r, c] / sqrt(mean of row r squared + eps) * weight[c].
__global__ void rms_norm_kernel(const float* X, const float* weight, float* Y, int rows, int cols,
                                float eps) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, const float* weight, float* Y, int rows, int cols, float eps) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
