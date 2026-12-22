#include <cuda_runtime.h>
#include <math.h>

// q is B x d, K and V are B x L x d, O is B x d. Only the first length[b] keys of
// conversation b are valid. d <= 128.
__global__ void decode_kernel(const float* q, const float* K, const float* V, const int* length,
                              float* O, int L, int d) {
    // Your code:
    // 1. A block owns one conversation. Split its length[b] keys between the warps.
    // 2. Each warp keeps m, l and acc for its keys, as in the one-pass loop of attention.
    // 3. Put every warp's m, l and acc into shared memory and wait for all of them.
    // 4. Merge them: rescale each to the largest m, add up, divide, and write O[b].
}

extern "C" void solve(const float* q, const float* K, const float* V, const int* length, float* O,
                      int B, int L, int d) {
    // Your code:
    // 1. Launch one block per conversation.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
