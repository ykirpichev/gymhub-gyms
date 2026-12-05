#include <cuda_runtime.h>
#include <math.h>

// X is rows x cols, Y is rows x k, both row-major. k <= 64.
// Y[r, :] = the k largest values of X[r, :], largest first.
__global__ void top_k_kernel(const float* X, float* Y, int rows, int cols, int k) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, float* Y, int rows, int cols, int k) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
