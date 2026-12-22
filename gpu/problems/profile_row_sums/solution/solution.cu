#include <cuda_runtime.h>

__device__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void row_sums_kernel(const float* __restrict__ X, float* __restrict__ out, int rows, int cols) {
    const float* row = X + (size_t)blockIdx.x * cols;
    float sum = 0.0f;
    if ((cols & 3) == 0) {                         // every row starts on a 16-byte boundary
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int c = threadIdx.x; c < cols / 4; c += blockDim.x) {
            float4 v = row4[c];
            sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += row[c];
    }
    __shared__ float part[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sum = warp_sum(sum);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < blockDim.x / 32 ? part[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) out[blockIdx.x] = sum;
    }
}

extern "C" void solve(const float* X, float* out, int rows, int cols) {
    row_sums_kernel<<<rows, 256>>>(X, out, rows, cols);
    cudaDeviceSynchronize();
}
