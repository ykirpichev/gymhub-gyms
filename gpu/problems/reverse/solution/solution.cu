#include <cuda_runtime.h>
__global__ void reverse_kernel(const float* A, float* B, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) B[i] = A[N - 1 - i];
}

extern "C" void solve(const float* A, float* B, int N) {
    reverse_kernel<<<(N + 255) / 256, 256>>>(A, B, N);
    cudaDeviceSynchronize();
}
