#include <cuda_runtime.h>

// C = A @ B with A of shape M x K, B of shape K x N and C of shape M x N, all row-major floats.
__global__ void matmul(const float* __restrict__ A, const float* __restrict__ B,
                       float* __restrict__ C, int M, int N, int K) {
    // Your code:
    // 1. Start simple: one thread per output (m, n), a loop over k, one write at the
    //    end. Test it.
    // 2. Then let a block own a tile of C. For each step along K, it loads one tile of
    //    A and one of B into shared memory.
    // 3. Synchronize the block after every load and before every overwrite of the
    //    tiles.
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    // Your code:
    // 1. Choose a grid that covers all M x N outputs, or all tiles of C. The sizes are
    //    not always multiples of your tile.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
