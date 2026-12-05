// GPU_GYM_STARTER
#include <cuda_runtime.h>

constexpr int kThreadsPerBlock = 256;

static int ceil_div(int a, int b) { return (a + b - 1) / b; }

// One thread per element. A, B and C are in GPU memory and hold N floats each.
__global__ void vector_add(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;  // the last block usually runs past the end
    // Your code: write element i of C.
}

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    vector_add<<<ceil_div(N, kThreadsPerBlock), kThreadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
