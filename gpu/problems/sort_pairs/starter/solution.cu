#include <cuda_runtime.h>

// Sort the pairs (keys[i], values[i]) by key, ascending and stable, into keys_out and values_out.
__global__ void scatter_kernel(const int* keys, const int* values, int* keys_dst, int* values_dst,
                               const int* start, int N, int shift) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const int* keys, const int* values, int* keys_out, int* values_out, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
