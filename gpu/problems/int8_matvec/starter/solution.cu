#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// W is N x K int8, row-major. scale is N floats, x is K halves, y is N floats.
__global__ void int8_matvec_kernel(const int8_t* W, const float* scale, const __half* x, float* y, int N, int K) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const int8_t* W, const float* scale, const __half* x, float* y, int N, int K) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
