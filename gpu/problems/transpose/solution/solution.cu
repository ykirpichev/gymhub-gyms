#include <cuda_runtime.h>
#define TILE 32

__global__ void transpose_kernel(const float* A, float* C, int M, int N) {
    __shared__ float tile[TILE][TILE + 1];               // +1: no bank conflicts
    int x = blockIdx.x * TILE + threadIdx.x;              // column of A
    int y = blockIdx.y * TILE + threadIdx.y;              // row of A
    for (int j = 0; j < TILE; j += blockDim.y)
        if (y + j < M && x < N) tile[threadIdx.y + j][threadIdx.x] = A[(size_t)(y + j) * N + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;                  // column of C (a row of A)
    y = blockIdx.x * TILE + threadIdx.y;                  // row of C (a column of A)
    for (int j = 0; j < TILE; j += blockDim.y)
        if (y + j < N && x < M) C[(size_t)(y + j) * M + x] = tile[threadIdx.x][threadIdx.y + j];
}

extern "C" void solve(const float* A, float* C, int M, int N) {
    dim3 threads(32, 8);                                  // each thread moves 4 elements
    dim3 blocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    transpose_kernel<<<blocks, threads>>>(A, C, M, N);
    cudaDeviceSynchronize();
}
