#include <cuda_runtime.h>
#include <cstdint>

__device__ float warp_sum(float v) {              // lane 0 ends up with the warp's total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Eight weights packed in one 32-bit word, times eight floats.
__device__ float dot8(unsigned w, float4 a, float4 b) {
    return ((int)(w & 15) - 8) * a.x + ((int)(w >> 4 & 15) - 8) * a.y +
           ((int)(w >> 8 & 15) - 8) * a.z + ((int)(w >> 12 & 15) - 8) * a.w +
           ((int)(w >> 16 & 15) - 8) * b.x + ((int)(w >> 20 & 15) - 8) * b.y +
           ((int)(w >> 24 & 15) - 8) * b.z + ((int)(w >> 28) - 8) * b.w;
}

// One warp per row. Each lane takes 8 neighbouring weights, so a warp covers 256 in one step.
__global__ void int4_kernel(const uint8_t* W, const float* scale, const float* x, float* y, int M, int N) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= M) return;                         // the same for the whole warp
    const unsigned* w = (const unsigned*)(W + (size_t)row * (N / 2));
    const float* s = scale + (size_t)row * (N / 32);
    const float4* v = (const float4*)x;
    float acc = 0.0f;
    for (int i = lane; i < N / 8; i += 32)
        acc += s[i / 4] * dot8(w[i], v[2 * i], v[2 * i + 1]);     // four lanes share a group and its scale
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

extern "C" void solve(const uint8_t* W, const float* scale, const float* x, float* y, int M, int N) {
    int4_kernel<<<(M + 7) / 8, 256>>>(W, scale, x, y, M, N);      // 8 warps, so 8 rows, per block
    cudaDeviceSynchronize();
}
