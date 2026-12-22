#include <cuda_runtime.h>
__device__ float warp_sum(float v) {          // lane 0 ends up with the warp's total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__global__ void spmv_warp(const float* row_ptr, const float* col_idx, const float* values,
                          const float* x, float* y, int rows) {
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    int begin = (int)row_ptr[r], end = (int)row_ptr[r + 1];
    float s = 0.0f;
    for (int p = begin + lane; p < end; p += 32) s += values[p] * x[(int)col_idx[p]];
    s = warp_sum(s);
    if (lane == 0) y[r] = s;                 // an empty row writes 0
}

extern "C" void solve(const float* row_ptr, const float* col_idx, const float* values,
                      const float* x, float* y, int rows, int cols, int nnz) {
    spmv_warp<<<(rows + 7) / 8, 256>>>(row_ptr, col_idx, values, x, y, rows);    // 8 warps, so 8 rows, per block
    cudaDeviceSynchronize();
}
