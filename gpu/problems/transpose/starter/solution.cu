#include <cuda_runtime.h>

// A is row-major M x N. C is row-major N x M.
__global__ void transpose_kernel(const float* A, float* C, int M, int N) {
    // Your code:
    // 1. Start simple: one thread per element (i, j), copy one value. Check that both i
    //    and j exist.
    // 2. When that passes, let a block own a small square tile of A instead.
    // 3. Read the tile into shared memory along rows of A, wait for the whole block,
    //    then write it along rows of C.
}

extern "C" void solve(const float* A, float* C, int M, int N) {
    // Your code:
    // 1. Choose blocks and threads for the elements (or the tiles) your kernel handles.
    //    M and N can be any size.
    // 2. Launch the kernel with <<<blocks, threads>>> (dim3 gives you a 2D grid).
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
