#include <cuda_runtime.h>

// X and Y are row-major rows x cols. Y[r, c] = X[r, c] / sqrt(mean of row r squared + eps) * weight[c].
__global__ void rms_norm_kernel(const float* X, const float* weight, float* Y, int rows, int cols,
                                float eps) {
    // Your code:
    // 1. Give each row to a group of threads that split its columns.
    // 2. Add up the squares: each thread for its share, then the group together.
    // 3. Scale and write the row. Try to do it without loading X a second time.
}

extern "C" void solve(const float* X, const float* weight, float* Y, int rows, int cols, float eps) {
    // Your code:
    // 1. Launch enough blocks for all rows. rows and cols can be any size.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
