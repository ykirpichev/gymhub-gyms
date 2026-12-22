#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

// The 8 bits of the E4M3 number nearest to v.
__device__ uint8_t to_e4m3(float v) {
    // Your code:
    // 1. Split v into its sign and its absolute value.
    // 2. 448 and above: return the bits of 448, with the sign.
    // 3. Below 2^-6: round to a multiple of 1/512.
    // 4. Everything else: round the FP32 bits to 3 fraction bits, then change the
    //    exponent bias from 127 to 7.
    return 0;
}

__global__ void quantize_kernel(const float* X, float scale, uint8_t* Y, int N) {
    // Your code: one thread per element. When it passes, try four elements per thread.
}

extern "C" void solve(const float* X, float scale, uint8_t* Y, int N) {
    // Your code:
    // 1. Launch enough blocks for all N elements.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
