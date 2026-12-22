#include <cuda_runtime.h>
__global__ void gelu_kernel(const float* X, float* Y, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = X[i];
        float u = 0.7978845608f * (x + 0.044715f * x * x * x);
        Y[i] = 0.5f * x * (1.0f + tanhf(u));
    }
}

extern "C" void solve(const float* X, float* Y, int N) {
    gelu_kernel<<<(N + 255) / 256, 256>>>(X, Y, N);
    cudaDeviceSynchronize();
}
