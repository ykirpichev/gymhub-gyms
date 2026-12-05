#include <cuda_runtime.h>
#include <math.h>

// Q, K, V, O are H x L x d, row-major. For each head h and row i:
// O[h, i] = softmax over j <= i of (Q[h, i] . K[h, j] / sqrt(d)), applied to the rows V[h, j].
__global__ void causal_attention_kernel(const float* Q, const float* K, const float* V, float* O,
                                        int H, int L, int d) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* O, int H, int L, int d) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
