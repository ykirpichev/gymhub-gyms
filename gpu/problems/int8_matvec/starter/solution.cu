#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// W is N x K int8, row-major. scale is N floats, x is K halves, y is N floats.
__global__ void int8_matvec_kernel(const int8_t* W, const float* scale, const __half* x, float* y, int N, int K) {
    // Your code:
    // 1. Give each row to a group of threads, as in matvec.
    // 2. Convert each weight and each x to float, multiply, and add up in FP32.
    // 3. Combine the partial sums, multiply by scale[row] once, and write y[row].
    // When it passes, load several weights with one wide load and unpack them in
    // registers.
}

extern "C" void solve(const int8_t* W, const float* scale, const __half* x, float* y, int N, int K) {
    // Your code:
    // 1. Work out how many rows one block handles, and launch enough blocks for N rows.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
