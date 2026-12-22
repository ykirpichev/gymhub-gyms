#include <cuda_runtime.h>

// A holds N whole numbers in [0, bins) stored as floats.
// counts[b] = how many times b appears in A.
__global__ void histogram_kernel(const float* A, float* counts, int N, int bins) {
    // Your code:
    // 1. Find this thread's element and turn it into a bin number with (int).
    // 2. Add 1 to that bin so that no update gets lost when other threads hit the same
    //    bin.
    // 3. When that passes, count into a histogram in shared memory first, and add the
    //    block's counts to the global ones once.
}

extern "C" void solve(const float* A, float* counts, int N, int bins) {
    // Your code:
    // 1. Set counts to zero.
    // 2. Launch enough blocks to cover N elements.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
