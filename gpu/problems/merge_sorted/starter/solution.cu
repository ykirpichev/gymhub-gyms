#include <cuda_runtime.h>

// A (NA values) and B (NB values) are sorted ascending. Write all NA + NB values to C, sorted ascending.
__global__ void merge_kernel(const float* A, const float* B, float* C, int NA, int NB) {
    // Your code:
    // 1. This thread writes a fixed number of values of C, starting at position d. Stop
    //    at NA + NB.
    // 2. Find how many of the first d values come from A and how many from B, with a
    //    binary search.
    // 3. Merge from there in the ordinary way until the share is full. On a tie, take
    //    from A first.
}

extern "C" void solve(const float* A, const float* B, float* C, int NA, int NB) {
    // Your code:
    // 1. Choose how many values one thread writes, and launch enough blocks for NA + NB
    //    values.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
