#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

// A is M x K and B is K x N, FP16, row-major. C is M x N, FP32, row-major. M, N, K are multiples of 16.
__global__ void gemm_fp16_kernel(const __half* A, const __half* B, float* C, int M, int N, int K) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const __half* A, const __half* B, float* C, int M, int N, int K) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
