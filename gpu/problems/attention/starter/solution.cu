#include <cuda_runtime.h>
#include <math.h>

// Q is N x d, K and V are M x d, O is N x d. All row-major.
// O = softmax(Q K^T / sqrt(d)) V, softmax over the M keys of each query row.
__global__ void attention_kernel(const float* Q, const float* K, const float* V, float* O, int N,
                                 int M, int d) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* O, int N, int M,
                      int d) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
