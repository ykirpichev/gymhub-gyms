#include <cuda_runtime.h>
#define T 32

// C = A @ B, with A of M x K, B of K x N and C of M x N, all row-major.
//
// This kernel compiles and follows the usual design. It has FOUR bugs. Fix them without changing the design:
// a block computes a T x T tile of C and brings one tile of A and one of B at a time into shared memory.
__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int y = threadIdx.y, x = threadIdx.x;
    int row = blockIdx.y * T + y, col = blockIdx.x * T + x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        if (row < M && k0 + x < K) As[y][x] = A[(size_t)row * N + k0 + x];
        if (k0 + y < K && col < N) Bs[y][x] = B[(size_t)(k0 + y) * N + col];
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[y][k] * Bs[k][x];
    }
    if (row < M && col < N) C[(size_t)row * N + col] = acc;
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(T, T), blocks(N / T, M / T);
    matmul_tiled<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
