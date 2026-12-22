#### The idea
Each token uses a different weight matrix, so a plain matmul does not apply directly. The simple correct kernel, one thread
per output that reads its token's expert matrix, loads `K × N` weights again for every token. Group the tokens by expert
first; then each group is an ordinary matmul with one weight matrix, and a tile of weights serves 32 tokens.

1. Count the tokens of each expert (a histogram of `expert`).
2. Scan the counts into offsets, and write each token's index into its expert's range: a counting sort.
3. Cut every group into tiles of up to 32 tokens, and launch one block per (row tile, column tile). A block gathers its
   rows of `X` through the permutation and scatters its results back to the same tokens' rows of `Y`.

#### A solution
```cuda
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
```

#### A faster version
The grouping stays the same. The matmul inside uses the 4 × 4 register tiles from `matmul`, on tiles of 64 tokens. On a Jetson
Orin it takes 60 to 70 ms against 113 ms for the kernel above.

```cuda
#include <vector>

#define SIDE 16          // SIDE x SIDE threads, 4 x 4 outputs each
#define TILE 64          // so a block owns 64 tokens and 64 columns
#define KT 32            // and stages 32 values of k at a time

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

// The register-tiled matmul, except that row r of the tile is token perm[first + r] and the weights are W[expert].
__global__ void grouped_kernel(const float* X, const float* W, float* Y, const int* perm, const RowTile* tiles,
                               int K, int N) {
    __shared__ float4 Xs[KT][SIDE], Ws[KT][SIDE];                // for each k: 64 tokens, 64 columns
    __shared__ int token[TILE];
    float *xs = (float*)Xs, *ws = (float*)Ws;
    const RowTile tile = tiles[blockIdx.y];
    const int n0 = blockIdx.x * TILE, t = threadIdx.y * SIDE + threadIdx.x;
    if (t < TILE) token[t] = t < tile.rows ? perm[tile.first + t] : -1;
    __syncthreads();
    const float* w = W + (size_t)tile.expert * K * N;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += KT) {
        for (int e = t; e < TILE * KT; e += SIDE * SIDE) {
            int r = e / KT, kx = k0 + e % KT, kw = e / TILE, n = n0 + e % TILE;
            xs[(e % KT) * TILE + r] = (token[r] >= 0 && kx < K) ? X[(size_t)token[r] * K + kx] : 0.0f;
            ws[e] = (k0 + kw < K && n < N) ? w[(size_t)(k0 + kw) * N + n] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < KT; ++k) {                            // 2 loads for 16 multiply-adds
            float4 a = Xs[k][threadIdx.y], b = Ws[k][threadIdx.x];
            acc[0][0] += a.x * b.x; acc[0][1] += a.x * b.y; acc[0][2] += a.x * b.z; acc[0][3] += a.x * b.w;
            acc[1][0] += a.y * b.x; acc[1][1] += a.y * b.y; acc[1][2] += a.y * b.z; acc[1][3] += a.y * b.w;
            acc[2][0] += a.z * b.x; acc[2][1] += a.z * b.y; acc[2][2] += a.z * b.z; acc[2][3] += a.z * b.w;
            acc[3][0] += a.w * b.x; acc[3][1] += a.w * b.y; acc[3][2] += a.w * b.z; acc[3][3] += a.w * b.w;
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            int row = token[threadIdx.y * 4 + i], n = n0 + threadIdx.x * 4 + j;
            if (row >= 0 && n < N) Y[(size_t)row * N + n] = acc[i][j];
        }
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
    dim3 blocks((N + TILE - 1) / TILE, tiles.size()), threads(SIDE, SIDE);
    grouped_kernel<<<blocks, threads>>>(X, W, Y, perm, device_tiles, K, N);
    cudaDeviceSynchronize();
    cudaFree(count); cudaFree(perm); cudaFree(device_tiles);
}
```

#### What it costs
The FLOPs are those of a dense `T × K × N` matmul, plus the padding of each group's last tile. Launching by tile and not by
expert is what handles the skew: expert 0 has 60 percent of the tokens here and simply gets 60 percent of the blocks.

The host scan costs one small copy in each direction. With hundreds of experts, or when the call must not wait for the GPU,
scan the counts in a kernel instead. The inner loop is the one from `matmul`, so the same next steps apply to it:
prefetching, wide global loads, Tensor Cores.

With very few tokens per expert, as in decoding, the kernel is memory-bound on the weights whatever you do.

#### Pitfalls
- Padding every expert to the largest group: correct, but wasteful under skewed routing.
- Forgetting the experts with no tokens: the scan must give them empty ranges, not garbage.
- `expert` holds floats; convert with `(int)`.

#### Follow-up answers

- **How do you group tokens by expert: sort, or a histogram and a scan for offsets?** A histogram, a scan and a scatter, which is a counting sort. The keys are small integers in `[0, E)`, so one pass with `O(T)` work is enough. A general sort would do several passes for the same result.
- **What happens to efficiency when one expert gets most of the tokens?** On one GPU, little happens if you launch by row tiles, because a big group simply has more tiles. What suffers is the small groups: a tile with 3 of 32 rows filled costs as much as a full one. Across GPUs the expert's owner becomes the slowest rank and everyone waits for it.
- **How does expert parallelism move tokens between GPUs, and what does it cost?** With an all-to-all before the experts and another after them. Each token's hidden vector travels to its expert's GPU and back, so the traffic is about `2 × tokens × hidden size × bytes per value`, and the exchange waits for the most loaded pair.
