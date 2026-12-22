#include <cuda_runtime.h>
__device__ float warp_sum(float v) {              // lane 0 ends up with the warp's total
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void dot_kernel(const float* A, const float* B, float* out, int N) {
    __shared__ float part[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        sum += A[i] * B[i];
    }

    sum = warp_sum(sum);
    if (lane == 0) part[warp] = sum;
    __syncthreads();                                    // 1. wait until every warp has written its part
    if (warp == 0) {
        sum = lane < blockDim.x / 32 ? part[lane] : 0.0f;  // 2. only 8 of the 32 entries were written
        sum = warp_sum(sum);
        if (lane == 0) atomicAdd(out, sum);                 // 3. blocks update out at the same time
    }
}

extern "C" void solve(const float* A, const float* B, float* out, int N) {
    int threads = 256;
    int blocks = min((N + threads - 1) / threads, 64);
    cudaMemset(out, 0, sizeof(float));                  // 4. out holds garbage before the call
    dot_kernel<<<blocks, threads>>>(A, B, out, N);
    cudaDeviceSynchronize();
}
