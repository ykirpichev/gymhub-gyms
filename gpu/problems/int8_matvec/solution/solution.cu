#include <cuda_runtime.h>
#include <cstdint>
#include <cuda_fp16.h>

__device__ float warp_sum(float v) {          // lane 0 ends up with the warp's total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Four weights packed in w times four halves packed in two 32-bit words.
__device__ float dot4(unsigned int w, unsigned int x01, unsigned int x23) {
    __half2 a = *reinterpret_cast<__half2*>(&x01), b = *reinterpret_cast<__half2*>(&x23);
    return (float)(int8_t)(w) * __low2float(a) + (float)(int8_t)(w >> 8) * __high2float(a) +
           (float)(int8_t)(w >> 16) * __low2float(b) + (float)(int8_t)(w >> 24) * __high2float(b);
}

// One warp per row.
__global__ void int8_matvec_kernel(const int8_t* W, const float* scale, const __half* x, float* y, int N, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= N) return;
    const int8_t* w = W + (size_t)row * K;
    float s = 0.0f;
    if (K % 16 == 0) {                        // rows are 16-byte aligned: 16 weights per load
        const uint4* w16 = reinterpret_cast<const uint4*>(w);
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        for (int k = lane; k < K / 16; k += 32) {
            uint4 q = w16[k], lo = x8[2 * k], hi = x8[2 * k + 1];
            s += dot4(q.x, lo.x, lo.y) + dot4(q.y, lo.z, lo.w) + dot4(q.z, hi.x, hi.y) + dot4(q.w, hi.z, hi.w);
        }
    } else {
        for (int k = lane; k < K; k += 32) s += (float)w[k] * __half2float(x[k]);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = scale[row] * s;
}

extern "C" void solve(const int8_t* W, const float* scale, const __half* x, float* y, int N, int K) {
    int8_matvec_kernel<<<(N + 7) / 8, 256>>>(W, scale, x, y, N, K);      // 8 warps, so 8 rows, per block
    cudaDeviceSynchronize();
}
