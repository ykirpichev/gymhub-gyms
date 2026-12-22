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

// Reads X once: a thread keeps its values in registers between the sum and the scale.
__global__ void rms_norm_once(const float* X, const float* weight, float* Y, int cols, float eps) {
    const float4* x = reinterpret_cast<const float4*>(X + (size_t)blockIdx.x * cols);
    const float4* w = reinterpret_cast<const float4*>(weight);
    float4* y = reinterpret_cast<float4*>(Y + (size_t)blockIdx.x * cols);
    float4 keep[4];
    float q = 0.0f;
    for (int k = 0, c = threadIdx.x; k < 4; k++, c += blockDim.x)
        if (c < cols / 4) {
            float4 v = keep[k] = x[c];
            q += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    float r = rsqrtf(block_sum(q) / cols + eps);
    for (int k = 0, c = threadIdx.x; k < 4; k++, c += blockDim.x)
        if (c < cols / 4) {
            float4 v = keep[k], g = w[c];
            y[c] = make_float4(v.x * r * g.x, v.y * r * g.y, v.z * r * g.z, v.w * r * g.w);
        }
}

// For any other width.
__global__ void rms_norm_twice(const float* X, const float* weight, float* Y, int cols, float eps) {
    const float* x = X + (size_t)blockIdx.x * cols;
    float* y = Y + (size_t)blockIdx.x * cols;
    float q = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) q += x[c] * x[c];
    float r = rsqrtf(block_sum(q) / cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) y[c] = x[c] * r * weight[c];
}

extern "C" void solve(const float* X, const float* weight, float* Y, int rows, int cols, float eps) {
    if (cols % 4 == 0 && cols <= 4096) rms_norm_once<<<rows, 256>>>(X, weight, Y, cols, eps);
    else rms_norm_twice<<<rows, 256>>>(X, weight, Y, cols, eps);
    cudaDeviceSynchronize();
}
