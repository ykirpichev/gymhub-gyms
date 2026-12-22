#include <cuda_runtime.h>

// out[0] = A[0] * B[0] + A[1] * B[1] + ... + A[N - 1] * B[N - 1].
//
// This kernel compiles and looks reasonable. It has FOUR bugs. Fix them without changing the design:
// a grid-stride loop, a warp-level reduction, a block-level reduction, one update of out per block.
__device__ float warp_sum(float v) {              // lane 0 ends up with the warp's total (this function is correct)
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
    if (warp == 0) {
        sum = warp_sum(part[lane]);
        if (lane == 0) out[0] += sum;
    }
}

extern "C" void solve(const float* A, const float* B, float* out, int N) {
    int threads = 256;
    int blocks = min((N + threads - 1) / threads, 64);
    dot_kernel<<<blocks, threads>>>(A, B, out, N);
    cudaDeviceSynchronize();
}
