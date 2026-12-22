#include <cuda_runtime.h>

// A is H x W, F is KH x KW, C is (H - KH + 1) x (W - KW + 1). All row-major.
// C[i, j] = sum over u, v of A[i + u, j + v] * F[u, v]
__global__ void conv2d_kernel(const float* A, const float* F, float* C, int H, int W, int KH,
                              int KW) {
    // Your code:
    // 1. Give this thread one output (i, j) and check that it exists. C is smaller than
    //    A.
    // 2. Add up the KH * KW products of the patch of A that starts at (i, j).
    // 3. When that passes, let a thread write several neighbouring outputs, so that it
    //    can use each input it loads more than once.
}

extern "C" void solve(const float* A, const float* F, float* C, int H, int W, int KH, int KW) {
    // Your code:
    // 1. Choose a 2D grid of 2D blocks (dim3) that covers all outputs, with x running
    //    along the columns.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
