#include <cuda_runtime.h>
#include <math.h>

// logits is rows x V, row-major. targets holds whole numbers in [0, V) stored as floats.
// loss[r] = log(sum_j exp(logits[r, j])) - logits[r, targets[r]]. Subtract the row max first.
__global__ void cross_entropy_kernel(const float* logits, const float* targets, float* loss,
                                     int rows, int V) {
    // Your code:
    // 1. Give each row to a group of threads that split its V scores.
    // 2. Compute the row's log-sum-exp. Start with two passes: the maximum, then the
    //    sum of exp(x - max).
    // 3. One thread writes loss[r] = log-sum-exp - (score of the target).
    // When it passes, do step 2 in one pass, with a running maximum and a running sum.
}

extern "C" void solve(const float* logits, const float* targets, float* loss, int rows, int V) {
    // Your code:
    // 1. Launch enough blocks for all rows. V goes up to about 50,000.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
