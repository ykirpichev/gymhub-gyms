#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>

// Q, K, V, O are G x T x d, FP16, row-major. For each group g and row i:
// O[g, i] = softmax over j <= i of (Q[g, i] . K[g, j] / sqrt(d)), applied to the rows V[g, j].
// Accumulate the scores, the softmax state and the output in FP32. T and d are multiples of 16, d <= 128.
__global__ void attention_fp16_kernel(const __half* Q, const __half* K, const __half* V, __half* O,
                                      int G, int T, int d) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const __half* Q, const __half* K, const __half* V, __half* O, int G, int T, int d) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
