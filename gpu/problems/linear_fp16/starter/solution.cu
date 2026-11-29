// GPU_GYM_STARTER
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

// X is M x K, W is N x K (one row per output feature), Y is M x N: all FP16, row-major. b has N floats.
// Y[m, n] = half(max(sum_k X[m, k] * W[n, k] + b[n], 0)), summed in FP32. M, N, K are multiples of 16.
__global__ void linear_fp16_kernel(const __half* X, const __half* W, const float* b, __half* Y,
                                   int M, int N, int K) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m < M && n < N) {
    }
}

extern "C" void solve(const __half* X, const __half* W, const float* b, __half* Y, int M, int N, int K) {
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    linear_fp16_kernel<<<blocks, threads>>>(X, W, b, Y, M, N, K);
    cudaDeviceSynchronize();
}
