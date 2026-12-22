#include <cuda_runtime.h>

#define TILE 32

// One block moves TILE channels x TILE pixels. Each of its 256 threads moves 4 elements.
__global__ void tiled_kernel(const float* X, float* Y, int C, int P) {
    __shared__ float tile[TILE][TILE + 1];                  // +1: a column read hits 32 different banks
    const float* x = X + (size_t)blockIdx.z * C * P;
    float* y = Y + (size_t)blockIdx.z * C * P;
    int p0 = blockIdx.x * TILE, c0 = blockIdx.y * TILE, tx = threadIdx.x;
    for (int j = threadIdx.y; j < TILE; j += blockDim.y)    // read along a channel row: coalesced
        if (c0 + j < C && p0 + tx < P) tile[j][tx] = x[(size_t)(c0 + j) * P + p0 + tx];
    __syncthreads();
    for (int j = threadIdx.y; j < TILE; j += blockDim.y)    // write along a pixel row: coalesced
        if (p0 + j < P && c0 + tx < C) y[(size_t)(p0 + j) * C + c0 + tx] = tile[tx][j];
}

// Small C: one thread per pixel, the channels in a register loop.
__global__ void few_channels_kernel(const float* X, float* Y, int N, int C, int P) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // pixel index over the whole batch
    if (i >= (size_t)N * P) return;
    size_t n = i / P, p = i % P;
    const float* x = X + n * C * P + p;
    float* y = Y + i * C;
    for (int c = 0; c < C; c++) y[c] = x[(size_t)c * P];
}

extern "C" void solve(const float* X, float* Y, int N, int C, int H, int W) {
    int P = H * W;
    if (C <= 8) {
        size_t total = (size_t)N * P;
        few_channels_kernel<<<(unsigned)((total + 255) / 256), 256>>>(X, Y, N, C, P);
    } else {
        dim3 grid((P + TILE - 1) / TILE, (C + TILE - 1) / TILE, N);
        tiled_kernel<<<grid, dim3(TILE, 8)>>>(X, Y, C, P);
    }
    cudaDeviceSynchronize();
}
