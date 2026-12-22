#include <cuda_runtime.h>

// X and Y are row-major rows x cols. Normalize each row, then scale by gamma and shift by beta.
__global__ void layer_norm_kernel(const float* X, const float* gamma, const float* beta, float* Y,
                                  int rows, int cols, float eps) {
    // Your code:
    // 1. Give each row to a group of threads that split its columns.
    // 2. Compute the row's mean together. Then compute the variance: the mean of (x -
    //    mean)^2.
    // 3. Each thread normalizes its own columns, multiplies by gamma[c], adds beta[c]
    //    and writes Y.
}

extern "C" void solve(const float* X, const float* gamma, const float* beta, float* Y, int rows,
                      int cols, float eps) {
    // Your code:
    // 1. Launch enough blocks for all rows. rows and cols can be any size.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
