#include <cuda_runtime.h>
__global__ void saxpy_kernel(const float* A, const float* B, float* C, float alpha, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = fmaf(alpha, A[i], B[i]);    // one fused multiply-add
}

extern "C" void solve(const float* A, const float* B, float* C, float alpha, int N) {
    saxpy_kernel<<<(N + 255) / 256, 256>>>(A, B, C, alpha, N);
    cudaDeviceSynchronize();
}
