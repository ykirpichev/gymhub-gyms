#include <cuda_runtime.h>

// Tanh approximation of GELU, applied to each element:
//   y = 0.5 * x * (1 + tanh(k0 * (x + k1 * x^3))),  k0 = sqrt(2 / pi), k1 = 0.044715
__global__ void gelu(const float* __restrict__ X, float* __restrict__ Y, int N) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* X, float* Y, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
