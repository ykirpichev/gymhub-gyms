#include <cuda_runtime.h>
__global__ void hist_kernel(const float* A, float* counts, int N, int bins) {
    extern __shared__ unsigned int local[];
    for (int b = threadIdx.x; b < bins; b += blockDim.x) local[b] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
        atomicAdd(&local[(int)A[i]], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < bins; b += blockDim.x)
        if (local[b]) atomicAdd(&counts[b], (float)local[b]);
}

extern "C" void solve(const float* A, float* counts, int N, int bins) {
    int threads = 256, sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaMemset(counts, 0, bins * sizeof(float));          // all-zero bits is 0.0f
    hist_kernel<<<4 * sms, threads, bins * sizeof(unsigned int)>>>(A, counts, N, bins);
    cudaDeviceSynchronize();
}
