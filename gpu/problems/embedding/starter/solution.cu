#include <cuda_runtime.h>

// ids holds N whole numbers in [0, V) stored as floats. table is V x D, out is N x D, row-major.
// out[i, d] = table[ids[i], d].
__global__ void embedding_kernel(const float* ids, const float* table, float* out, int N, int V,
                                 int D) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* ids, const float* table, float* out, int N, int V, int D) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
