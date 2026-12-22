#include <cuda_runtime.h>
#include <cstdint>

// W holds two weights per byte, low 4 bits first; a weight is (4-bit number) - 8.
// scale holds one float for each group of 32 weights of a row. N is a multiple of 32.
__global__ void int4_kernel(const uint8_t* W, const float* scale, const float* x, float* y, int M, int N) {
    // Your code:
    // 1. Give each row to a group of threads, as in int8_matvec.
    // 2. Unpack a weight: pick the right half of its byte, then subtract 8.
    // 3. Add up weight * x over a group of 32, then multiply by the group's scale.
    // 4. Combine the threads' sums and write y[row].
    // When it passes, try more than one weight per load, and bench each version.
}

extern "C" void solve(const uint8_t* W, const float* scale, const float* x, float* y, int M, int N) {
    // Your code:
    // 1. Work out how many rows one block handles, and launch enough blocks for M rows.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
