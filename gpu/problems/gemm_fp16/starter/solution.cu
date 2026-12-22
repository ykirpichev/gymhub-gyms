#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

// A is M x K and B is K x N, FP16, row-major. C is M x N, FP32, row-major. M, N, K are multiples of 16.
__global__ void gemm_fp16_kernel(const __half* A, const __half* B, float* C, int M, int N, int K) {
    // Your code:
    // 1. Each warp owns one 16 x 16 tile of C. Work out which one from the block and
    //    the warp number.
    // 2. Declare the WMMA fragments: a tile of A, a tile of B, and an FP32 accumulator
    //    that starts at 0.
    // 3. Walk along K in steps of 16: load both tiles, multiply and accumulate.
    // 4. Store the accumulator into C. The leading dimension is the row length of the
    //    whole matrix.
}

extern "C" void solve(const __half* A, const __half* B, float* C, int M, int N, int K) {
    // Your code:
    // 1. Choose blocks of whole warps, and a grid that covers the (M / 16) x (N / 16)
    //    output tiles.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
