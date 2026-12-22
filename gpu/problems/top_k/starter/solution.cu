#include <cuda_runtime.h>
#include <math.h>

// X is rows x cols, Y is rows x k, both row-major. k <= 64.
// Y[r, :] = the k largest values of X[r, :], largest first.
__global__ void top_k_kernel(const float* X, float* Y, int rows, int cols, int k) {
    // Your code:
    // 1. Give each row to a group of threads that split its columns.
    // 2. Each thread keeps a sorted list of the k best values it has seen. Most new
    //    values do not make the list.
    // 3. Merge the threads' lists until one list of k values is left, and write it to
    //    Y, largest first.
}

extern "C" void solve(const float* X, float* Y, int rows, int cols, int k) {
    // Your code:
    // 1. Launch enough blocks for all rows. Shared memory per block is limited: count
    //    what your lists need.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
