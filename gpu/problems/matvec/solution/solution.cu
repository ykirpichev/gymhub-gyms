#include <cuda_runtime.h>
__device__ float warp_sum(float v) {          // lane 0 ends up with the warp's total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__global__ void matvec_kernel(const float* A, const float* x, float* y, int M, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= M) return;                       // the whole warp leaves together
    const float* a = A + (size_t)row * K;
    float s = 0.0f;
    for (int k = lane; k < K; k += 32) s += a[k] * x[k];
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

extern "C" void solve(const float* A, const float* x, float* y, int M, int K) {
    int threads = 256;                          // 8 rows per block
    matvec_kernel<<<(M + 7) / 8, threads>>>(A, x, y, M, K);
    cudaDeviceSynchronize();
}
