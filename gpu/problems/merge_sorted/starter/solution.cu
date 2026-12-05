#include <cuda_runtime.h>

// A (NA values) and B (NB values) are sorted ascending. Write all NA + NB values to C, sorted ascending.
__global__ void merge_kernel(const float* A, const float* B, float* C, int NA, int NB) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, const float* B, float* C, int NA, int NB) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
