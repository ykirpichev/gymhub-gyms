#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

// X is M x K, W is N x K (one row per output feature), Y is M x N: all FP16, row-major. b has N floats.
// Y[m, n] = half(max(sum_k X[m, k] * W[n, k] + b[n], 0)), summed in FP32. M, N, K are multiples of 16.
__global__ void linear_fp16_kernel(const __half* X, const __half* W, const float* b, __half* Y,
                                   int M, int N, int K) {
    // Your code:
    // 1. Each warp owns one 16 x 16 tile of Y. Accumulate X @ W.T for it on Tensor
    //    Cores, as in gemm_fp16. W is already transposed: one row per output feature.
    //    Pick the fragment layout that fits.
    // 2. Move the finished FP32 tile to a place where each thread can reach single
    //    elements.
    // 3. For every element: add b[n], apply ReLU, convert to FP16, write Y once.
}

extern "C" void solve(const __half* X, const __half* W, const float* b, __half* Y, int M, int N, int K) {
    // Your code:
    // 1. Choose blocks of whole warps, and a grid that covers the (M / 16) x (N / 16)
    //    output tiles.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
