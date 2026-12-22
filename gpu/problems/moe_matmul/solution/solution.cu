#include <cuda_runtime.h>
#include <vector>

#define TILE 32

// Tokens per expert.
__global__ void count_kernel(const float* expert, int* count, int T) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) atomicAdd(&count[(int)expert[t]], 1);
}

// perm lists the tokens of expert 0, then expert 1, ... next[e] starts at expert e's offset.
__global__ void group_kernel(const float* expert, int* next, int* perm, int T) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) perm[atomicAdd(&next[(int)expert[t]], 1)] = t;
}

struct RowTile { int expert, first, rows; };             // up to TILE tokens of one expert: perm[first ...]

// The tiled matmul, except that row r of the tile is token perm[first + r] and the weights are W[expert].
__global__ void grouped_kernel(const float* X, const float* W, float* Y, const int* perm, const RowTile* tiles,
                               int K, int N) {
    __shared__ float Xs[TILE][TILE], Ws[TILE][TILE];
    RowTile tile = tiles[blockIdx.y];
    int r = threadIdx.y, c = threadIdx.x, n = blockIdx.x * TILE + c;
    int token = r < tile.rows ? perm[tile.first + r] : -1;
    const float* w = W + (size_t)tile.expert * K * N;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        Xs[r][c] = (token >= 0 && k0 + c < K) ? X[(size_t)token * K + k0 + c] : 0.0f;
        Ws[r][c] = (k0 + r < K && n < N) ? w[(size_t)(k0 + r) * N + n] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += Xs[r][k] * Ws[k][c];
        __syncthreads();
    }
    if (token >= 0 && n < N) Y[(size_t)token * N + n] = acc;
}

extern "C" void solve(const float* X, const float* expert, const float* W, float* Y, int T, int E, int K, int N) {
    int *count, *perm;
    cudaMalloc(&count, E * sizeof(int));
    cudaMalloc(&perm, T * sizeof(int));
    cudaMemset(count, 0, E * sizeof(int));
    count_kernel<<<(T + 255) / 256, 256>>>(expert, count, T);

    // E is small: scan the counts and cut each group into row tiles on the host.
    std::vector<int> counts(E), start(E);
    cudaMemcpy(counts.data(), count, E * sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<RowTile> tiles;
    for (int e = 0, sum = 0; e < E; sum += counts[e++]) {
        start[e] = sum;
        for (int i = 0; i < counts[e]; i += TILE) tiles.push_back({e, sum + i, min(TILE, counts[e] - i)});
    }
    RowTile* device_tiles;
    cudaMalloc(&device_tiles, tiles.size() * sizeof(RowTile));
    cudaMemcpy(device_tiles, tiles.data(), tiles.size() * sizeof(RowTile), cudaMemcpyHostToDevice);
    cudaMemcpy(count, start.data(), E * sizeof(int), cudaMemcpyHostToDevice);

    group_kernel<<<(T + 255) / 256, 256>>>(expert, count, perm, T);
    dim3 blocks((N + TILE - 1) / TILE, tiles.size()), threads(TILE, TILE);
    grouped_kernel<<<blocks, threads>>>(X, W, Y, perm, device_tiles, K, N);
    cudaDeviceSynchronize();
    cudaFree(count); cudaFree(perm); cudaFree(device_tiles);
}
