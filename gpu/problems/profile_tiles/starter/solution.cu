#include <cuda_runtime.h>
#define T 32

// C = A @ B, with A of M x K, B of K x N and C of M x N, all row-major. The result is correct.
//
// "I store the tile of B transposed, so that the inner loop walks along a row of both tiles.
//  That is what makes a matmul fast on a CPU."
__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int y = threadIdx.y, x = threadIdx.x;
    int row = blockIdx.y * T + y, col = blockIdx.x * T + x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[y][x] = (row < M && k0 + x < K) ? A[(size_t)row * K + k0 + x] : 0.0f;
        Bs[x][y] = (k0 + y < K && col < N) ? B[(size_t)(k0 + y) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[y][k] * Bs[x][k];
        __syncthreads();
    }
    if (row < M && col < N) C[(size_t)row * N + col] = acc;
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(T, T), blocks((N + T - 1) / T, (M + T - 1) / T);
    matmul_tiled<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
