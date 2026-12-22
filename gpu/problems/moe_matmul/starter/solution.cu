#include <cuda_runtime.h>

// X is T x K, W is E x K x N, Y is T x N, all row-major. expert holds whole numbers in [0, E)
// stored as floats. Y[t, n] = sum_k X[t, k] * W[expert[t], k, n].
__global__ void moe_matmul_kernel(const float* X, const float* expert, const float* W, float* Y,
                                  int T, int E, int K, int N) {
    // Your code:
    // 1. Start simple: one thread per output (t, n), look up the token's expert, loop
    //    over k.
    // 2. When that passes, work on groups: let a block handle a tile of tokens that all
    //    use the same expert.
    // 3. Gather those rows of X, multiply as in matmul, and write each result to its
    //    own token's row of Y.
}

extern "C" void solve(const float* X, const float* expert, const float* W, float* Y, int T, int E,
                      int K, int N) {
    // Your code:
    // The simple version needs one launch that covers all T x N outputs. For the
    // grouped version:
    // 1. Count the tokens per expert, scan the counts, and list the tokens group by
    //    group (cudaMalloc).
    // 2. Launch one block per tile over all groups. A tile never mixes two experts.
    // 3. Synchronize, and free the scratch memory.
}
