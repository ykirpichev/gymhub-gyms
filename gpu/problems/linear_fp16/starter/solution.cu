#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

// X is M x K, W is N x K (one row per output feature), Y is M x N: all FP16, row-major. b has N floats.
// Y[m, n] = half(max(sum_k X[m, k] * W[n, k] + b[n], 0)), summed in FP32. M, N, K are multiples of 16.
__global__ void linear_fp16_kernel(const __half* X, const __half* W, const float* b, __half* Y,
                                   int M, int N, int K) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const __half* X, const __half* W, const float* b, __half* Y, int M, int N, int K) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
