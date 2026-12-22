#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>

// Q, K, V, O are G x T x d, FP16, row-major. For each group g and row i:
// O[g, i] = softmax over j <= i of (Q[g, i] . K[g, j] / sqrt(d)), applied to the rows V[g, j].
// Accumulate the scores, the softmax state and the output in FP32. T and d are multiples of 16, d <= 128.
__global__ void attention_fp16_kernel(const __half* Q, const __half* K, const __half* V, __half* O,
                                      int G, int T, int d) {
    // Your code:
    // 1. A warp (or a block of several warps) owns one group and a tile of query rows.
    // 2. For each key tile up to the diagonal: compute the scores on Tensor Cores.
    // 3. Mask, scale and update the running maximum and sum, all in FP32.
    // 4. Add the weighted V tile to the output. Rows whose maximum grew must be
    //    rescaled first.
    // 5. Divide by the sum, convert to FP16 and write the rows of O.
}

extern "C" void solve(const __half* Q, const __half* K, const __half* V, __half* O, int G, int T, int d) {
    // Your code:
    // 1. Launch enough blocks of whole warps for all groups and all query tiles.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
