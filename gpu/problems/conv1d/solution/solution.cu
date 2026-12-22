#include <cuda_runtime.h>
__global__ void conv1d_kernel(const float* A, const float* W, float* C, int N, int K) {
    extern __shared__ float s[];
    float* a = s;                                   // blockDim.x + K - 1 inputs
    float* w = s + blockDim.x + K - 1;              // K weights
    int base = blockIdx.x * blockDim.x;
    for (int t = threadIdx.x; t < blockDim.x + K - 1; t += blockDim.x)
        a[t] = base + t < N ? A[base + t] : 0.0f;
    for (int t = threadIdx.x; t < K; t += blockDim.x) w[t] = W[t];
    __syncthreads();
    int i = base + threadIdx.x;
    if (i < N - K + 1) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += a[threadIdx.x + k] * w[k];
        C[i] = acc;
    }
}

extern "C" void solve(const float* A, const float* W, float* C, int N, int K) {
    int threads = 256, out = N - K + 1;
    size_t shared = (threads + 2 * K - 1) * sizeof(float);
    conv1d_kernel<<<(out + threads - 1) / threads, threads, shared>>>(A, W, C, N, K);
    cudaDeviceSynchronize();
}
