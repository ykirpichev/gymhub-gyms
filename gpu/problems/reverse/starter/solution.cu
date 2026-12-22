#include <cuda_runtime.h>

// B[i] = A[N - 1 - i]. A is not changed.
__global__ void reverse_kernel(const float* A, float* B, int N) {
    // Your code:
    // 1. Let this thread own output element i. Check that it exists.
    // 2. Work out which element of A belongs there. Test your formula on i = 0 and i =
    //    N - 1.
    // 3. Copy that one value.
}

extern "C" void solve(const float* A, float* B, int N) {
    // Your code:
    // 1. Pick a block size (256 threads is a good first choice) and enough blocks for N
    //    threads. Round up.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
