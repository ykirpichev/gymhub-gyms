#include <cuda_runtime.h>

__global__ void vector_add(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int N) {
    // Your code:
    // 1. Work out which element i belongs to this thread, from its block's number and
    //    its own number.
    // 2. The last block can have more threads than elements left: those threads must
    //    return.
    // 3. Write C[i].
}

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    // Your code:
    // 1. Pick a block size (256 threads is a good first choice) and enough blocks for N
    //    threads. Round up.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
