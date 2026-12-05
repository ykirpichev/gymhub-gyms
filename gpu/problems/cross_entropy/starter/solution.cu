#include <cuda_runtime.h>
#include <math.h>

// logits is rows x V, row-major. targets holds whole numbers in [0, V) stored as floats.
// loss[r] = log(sum_j exp(logits[r, j])) - logits[r, targets[r]]. Subtract the row max first.
__global__ void cross_entropy_kernel(const float* logits, const float* targets, float* loss,
                                     int rows, int V) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* logits, const float* targets, float* loss, int rows, int V) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
