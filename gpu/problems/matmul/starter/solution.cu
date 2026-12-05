// GPU_GYM_STARTER
#include <cuda_runtime.h>

constexpr int kTile = 16;  // a kTile x kTile block of threads computes a kTile x kTile tile of C

static int ceil_div(int a, int b) { return (a + b - 1) / b; }

// C = A @ B with A of shape M x K, B of shape K x N and C of shape M x N, all row-major floats.
// Thread (row, col) of the grid owns C[row][col]; threadIdx.x walks along a row of C.
__global__ void matmul(const float* __restrict__ A, const float* __restrict__ B,
                       float* __restrict__ C, int M, int N, int K) {
    const int col = blockIdx.x * kTile + threadIdx.x;
    const int row = blockIdx.y * kTile + threadIdx.y;
    if (row >= M || col >= N) return;
    // Your code: the dot product of row `row` of A and column `col` of B, written to C.
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(kTile, kTile);
    dim3 grid(ceil_div(N, kTile), ceil_div(M, kTile));
    matmul<<<grid, block>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
