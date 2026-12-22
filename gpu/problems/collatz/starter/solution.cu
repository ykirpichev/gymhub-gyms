#include <cuda_runtime.h>

// S[i] = how many steps A[i] takes to reach 1. One step: n -> n / 2 if n is even, n -> 3n + 1 if n is odd.
// The values on the way do not fit in 32 bits.
__global__ void collatz_kernel(const int* A, int* S, int N) {
    // Your code: one value per thread first. Then look for a way to do several steps at
    // once.
}

extern "C" void solve(const int* A, int* S, int N) {
    // Your code: launch enough blocks for N threads, then wait for them with
    // cudaDeviceSynchronize().
}
