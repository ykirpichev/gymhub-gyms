#include <cuda_runtime.h>

// X and Y are row-major rows x cols. Softmax each row independently.
__global__ void softmax_kernel(const float* X, float* Y, int rows, int cols) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, float* Y, int rows, int cols) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
