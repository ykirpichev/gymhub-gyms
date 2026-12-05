#include <cuda_runtime.h>

// A holds N whole numbers in [0, bins) stored as floats.
// counts[b] = how many times b appears in A.
__global__ void histogram_kernel(const float* A, float* counts, int N, int bins) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, float* counts, int N, int bins) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
