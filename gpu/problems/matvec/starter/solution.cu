#include <cuda_runtime.h>

// A is row-major M x K. y[r] = sum over k of A[r * K + k] * x[k].
__global__ void matvec_kernel(const float* A, const float* x, float* y, int M, int K) {
    // Your code:
    // 1. Give each row to a group of threads, for example a warp. Which row is this
    //    thread's?
    // 2. The group walks along the row together, each thread adding up its own share of
    //    the products.
    // 3. Combine the partial sums inside the group. One thread writes y[row].
}

extern "C" void solve(const float* A, const float* x, float* y, int M, int K) {
    // Your code:
    // 1. Work out how many rows one block handles, and launch enough blocks for M rows.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
