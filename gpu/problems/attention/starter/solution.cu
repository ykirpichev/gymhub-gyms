#include <cuda_runtime.h>
#include <math.h>

// Q is N x d, K and V are M x d, O is N x d. All row-major.
// O = softmax(Q K^T / sqrt(d)) V, softmax over the M keys of each query row.
__global__ void attention_kernel(const float* Q, const float* K, const float* V, float* O, int N,
                                 int M, int d) {
    // Your code:
    // 1. A block (or a thread, to begin with) owns some query rows.
    // 2. For every key: compute its score against the query, scaled by 1 / sqrt(d).
    // 3. Turn the scores into weights and add up the weighted rows of V. The running
    //    maximum, sum and output of the example do this without storing the scores.
    // 4. Divide by the sum of the weights and write the rows of O.
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* O, int N, int M,
                      int d) {
    // Your code:
    // 1. Launch enough blocks for all N query rows.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
