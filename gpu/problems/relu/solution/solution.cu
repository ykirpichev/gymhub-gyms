#include <cuda_runtime.h>
__global__ void relu_kernel(const float* A, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = fmaxf(A[i], 0.0f);
}

extern "C" void solve(const float* A, float* C, int N) {
    relu_kernel<<<(N + 255) / 256, 256>>>(A, C, N);
    cudaDeviceSynchronize();
}
