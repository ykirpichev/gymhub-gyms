#include <cuda_runtime.h>
__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Every thread gets the block's total. blockDim.x is a multiple of 32.
__device__ float block_sum(float v) {
    __shared__ float part[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) part[0] = v;
    __syncthreads();
    float total = part[0];
    __syncthreads();                            // part[] is reused by the next call
    return total;
}

__global__ void reduce_kernel(const float* A, float* out, int N) {
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
        v += A[i];
    v = block_sum(v);
    if (threadIdx.x == 0) atomicAdd(out, v);
}

extern "C" void solve(const float* A, float* out, int N) {
    int threads = 256, sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks = min((N + threads - 1) / threads, 8 * sms);   // enough to fill the GPU, no more
    cudaMemset(out, 0, sizeof(float));                          // out starts as NaN
    reduce_kernel<<<blocks, threads>>>(A, out, N);
    cudaDeviceSynchronize();
}
