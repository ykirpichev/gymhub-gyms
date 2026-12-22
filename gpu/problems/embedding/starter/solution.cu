#include <cuda_runtime.h>

// ids holds N whole numbers in [0, V) stored as floats. table is V x D, out is N x D, row-major.
// out[i, d] = table[ids[i], d].
__global__ void embedding_kernel(const float* ids, const float* table, float* out, int N, int V,
                                 int D) {
    // Your code:
    // 1. Decide which output numbers (i, d) this thread copies. Neighbouring threads
    //    should read neighbouring addresses.
    // 2. Read the token's id and convert it to an int.
    // 3. Copy from that row of table to row i of out.
}

extern "C" void solve(const float* ids, const float* table, float* out, int N, int V, int D) {
    // Your code:
    // 1. Pick a grid that matches your choice in the kernel: blocks and threads must
    //    cover all N * D output numbers.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
