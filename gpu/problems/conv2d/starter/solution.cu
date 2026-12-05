#include <cuda_runtime.h>

// A is H x W, F is KH x KW, C is (H - KH + 1) x (W - KW + 1). All row-major.
// C[i, j] = sum over u, v of A[i + u, j + v] * F[u, v]
__global__ void conv2d_kernel(const float* A, const float* F, float* C, int H, int W, int KH,
                              int KW) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, const float* F, float* C, int H, int W, int KH, int KW) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
