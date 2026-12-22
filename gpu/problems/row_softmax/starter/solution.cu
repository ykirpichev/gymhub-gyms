#include <cuda_runtime.h>

// X and Y are row-major rows x cols. Softmax each row independently.
__global__ void softmax_kernel(const float* X, float* Y, int rows, int cols) {
    // Your code:
    // 1. Give each row to a group of threads that split its columns (one thread per row
    //    is a fine first version).
    // 2. Find the row's largest value: each thread for its share, then the group
    //    together.
    // 3. Add up exp(x - max) the same way.
    // 4. Write exp(x - max) / sum for every column.
}

extern "C" void solve(const float* X, float* Y, int rows, int cols) {
    // Your code:
    // 1. Launch enough blocks for all rows. rows and cols can be any size.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
