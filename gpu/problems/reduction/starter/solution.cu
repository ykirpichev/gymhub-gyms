#include <cuda_runtime.h>

__global__ void reduce_kernel(const float* A, float* out, int N) {
    // Your code:
    // 1. Each thread adds up several elements of A in a local variable. No thread waits
    //    for another here.
    // 2. The threads of the block combine their sums, through shared memory or warp
    //    shuffles.
    // 3. One thread per block adds the block's total to out[0]. Other blocks do the
    //    same at the same time.
}

extern "C" void solve(const float* A, float* out, int N) {
    // Your code:
    // 1. out holds garbage, not 0. Set it before the launch if your blocks add to it.
    // 2. Choose the grid: a fixed number of blocks, each looping over many elements,
    //    works for any N.
    // 3. Launch, then call cudaDeviceSynchronize().
}
