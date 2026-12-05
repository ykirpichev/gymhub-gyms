#include <cuda_runtime.h>

// X is rows x (2 * cols): each row is [gate | up]. Y is rows x cols.
// Y[r, c] = silu(gate[r, c]) * up[r, c], silu(g) = g / (1 + exp(-g)).
__global__ void swiglu_kernel(const float* X, float* Y, int rows, int cols) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, float* Y, int rows, int cols) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
