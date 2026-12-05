// GPU_GYM_STARTER
#include <cuda_runtime.h>

constexpr int kThreadsPerBlock = 256;

static int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Tanh approximation of GELU, applied to each element:
//   y = 0.5 * x * (1 + tanh(k0 * (x + k1 * x^3))),  k0 = sqrt(2 / pi), k1 = 0.044715
__global__ void gelu(const float* __restrict__ X, float* __restrict__ Y, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    // Your code: Y[i] from X[i]. Keep every constant a float (0.5f, not 0.5).
}

extern "C" void solve(const float* X, float* Y, int N) {
    gelu<<<ceil_div(N, kThreadsPerBlock), kThreadsPerBlock>>>(X, Y, N);
    cudaDeviceSynchronize();
}
