#include <cuda_runtime.h>

// Inclusive scan: B[i] = A[0] + ... + A[i].
__global__ void scan_kernel(const float* A, float* B, int N) {
    // Your code:
    // 1. This block owns one chunk of A. Load it into shared memory.
    // 2. Turn the chunk into running totals, so that the block's threads work at the
    //    same time.
    // 3. Write the totals to B, and pass the chunk's grand total on: later blocks need
    //    it.
}

extern "C" void solve(const float* A, float* B, int N) {
    // Your code:
    // One launch is enough only if everything fits in one block. For a longer array:
    // 1. Scan every chunk and keep one total per chunk in scratch memory (cudaMalloc).
    // 2. Scan the list of totals.
    // 3. Add to each chunk the total of all chunks before it. Then synchronize and free
    //    the scratch memory.
}
