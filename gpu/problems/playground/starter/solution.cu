// Already solved: run `gpu-gym test playground` to check that this machine can build and time a kernel.
#include <cuda_runtime.h>

constexpr int kThreadsPerBlock = 256;

static int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Thread i of the grid owns element i. Threads past the end do nothing.
__global__ void playground_add(const float* __restrict__ A, const float* __restrict__ B,
                               float* __restrict__ C, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    C[i] = A[i] + B[i];
}

// solve() receives device pointers, launches the kernel and waits for it. It returns nothing: the result is C.
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    playground_add<<<ceil_div(N, kThreadsPerBlock), kThreadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
