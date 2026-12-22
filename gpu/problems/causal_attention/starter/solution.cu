#include <cuda_runtime.h>
#include <math.h>

// Q, K, V, O are H x L x d, row-major. For each head h and row i:
// O[h, i] = softmax over j <= i of (Q[h, i] . K[h, j] / sqrt(d)), applied to the rows V[h, j].
__global__ void causal_attention_kernel(const float* Q, const float* K, const float* V, float* O,
                                        int H, int L, int d) {
    // Your code:
    // 1. A block owns one head and a tile of query rows.
    // 2. Walk over the keys in tiles, as in attention, with a running maximum, sum and
    //    output per query row.
    // 3. Stop at the diagonal: later keys are never needed. In the tile on the
    //    diagonal, leave out keys j > i.
    // 4. Divide by the sum and write the rows of O.
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* O, int H, int L, int d) {
    // Your code:
    // 1. Launch enough blocks for all heads and all query tiles.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
