#include <cuda_runtime.h>

// X is rows x (2 * cols): each row is [gate | up]. Y is rows x cols.
// Y[r, c] = silu(gate[r, c]) * up[r, c], silu(g) = g / (1 + exp(-g)).
__global__ void swiglu_kernel(const float* X, float* Y, int rows, int cols) {
    // Your code:
    // 1. Give this thread one output (r, c) and check that it exists.
    // 2. Load its gate and its up value: same row of X, cols places apart.
    // 3. Compute silu(gate) * up and write it. Check what your formula does for a gate
    //    of -200.
}

extern "C" void solve(const float* X, float* Y, int rows, int cols) {
    // Your code:
    // 1. Pick a block size (256 threads is a good first choice) and enough blocks for
    //    rows * cols threads. Round up.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
