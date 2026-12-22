#include <cuda_runtime.h>

// Y = the elements of X that are > 0, in order, followed by zeros. count[0] = how many were kept.
// count is a device pointer: write it from a kernel or with cudaMemcpy.
__global__ void scatter_kernel(const float* X, float* Y, const int* block_offset, int N) {
    // Your code:
    // This is the last of three steps: every block already knows where its output
    // starts (block_offset).
    // 1. Decide which of the block's elements are kept.
    // 2. For each kept element, count the kept elements before it in this block.
    // 3. Write it to Y at block offset + that count.
}

extern "C" void solve(const float* X, float* Y, int* count, int N) {
    // Your code:
    // 1. A first kernel counts the kept elements of every block (scratch memory:
    //    cudaMalloc).
    // 2. Turn the counts into starting positions with an exclusive scan. The grand
    //    total goes to count[0].
    // 3. Fill Y with zeros, launch the scatter kernel, synchronize, and free the
    //    scratch memory.
}
