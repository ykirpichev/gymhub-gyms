#include <cuda_runtime.h>
__global__ void collatz_kernel(const int* A, int* S, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    unsigned long long n = A[i];
    int steps = __ffsll(n) - 1;          // trailing zero bits: that many halvings in one shift
    n >>= steps;
    while (n != 1) {                     // n is odd here
        n = 3 * n + 1;
        int z = __ffsll(n) - 1;
        n >>= z;
        steps += z + 1;
    }
    S[i] = steps;
}

extern "C" void solve(const int* A, int* S, int N) {
    collatz_kernel<<<(N + 255) / 256, 256>>>(A, S, N);
    cudaDeviceSynchronize();
}
