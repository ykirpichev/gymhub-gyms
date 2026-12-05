#include <cuda_runtime.h>
#include <math.h>

// B = A sorted in ascending order. N is any size; pad to a power of two with INFINITY if you need to.
__global__ void sort_step_kernel(float* buf, int n, int size, int stride) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* A, float* B, int N) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
