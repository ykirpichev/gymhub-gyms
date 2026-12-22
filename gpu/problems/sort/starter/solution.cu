#include <cuda_runtime.h>
#include <math.h>

// B = A sorted in ascending order. N is any size; pad to a power of two with INFINITY if you need to.
__global__ void sort_step_kernel(float* buf, int n, int size, int stride) {
    // Your code:
    // One step of a bitonic sort (for a radix sort, replace this kernel with your own).
    // 1. Turn this thread's number into a pair of positions that are stride apart.
    //    Half as many threads as values are enough.
    // 2. Work out whether this pair should be small first or large first.
    // 3. Swap the two values if they are in the wrong order.
}

extern "C" void solve(const float* A, float* B, int N) {
    // Your code:
    // 1. Copy A to a scratch buffer whose size is a power of two (cudaMalloc), and fill
    //    the rest with INFINITY.
    // 2. Run the steps in order: size = 2, 4, 8, up to n. For each size, the stride
    //    starts at half the size and halves down to 1.
    // 3. Copy the first N values to B, synchronize, and free the scratch buffer.
}
