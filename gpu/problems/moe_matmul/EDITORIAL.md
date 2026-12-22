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

#### What it costs
The FLOPs are those of a dense `T × K × N` matmul, plus the padding of each group's last tile. Launching by tile and not by
expert is what handles the skew: expert 0 has 60 percent of the tokens here and simply gets 60 percent of the blocks.

The host scan costs one small copy in each direction. With hundreds of experts, or when the call must not wait for the GPU,
scan the counts in a kernel instead. The tiled inner loop is the plain one from `matmul`, so the same ladder applies to it:
register tiles, wide loads, double buffering, Tensor Cores.

With very few tokens per expert, as in decoding, the kernel is memory-bound on the weights whatever you do.

#### Pitfalls
- Padding every expert to the largest group: correct, but wasteful under skewed routing.
- Forgetting the experts with no tokens: the scan must give them empty ranges, not garbage.
- `expert` holds floats; convert with `(int)`.

#### Follow-up answers

- **How do you group tokens by expert: sort, or a histogram and a scan for offsets?** A histogram, a scan and a scatter, which is a counting sort. The keys are small integers in `[0, E)`, so one pass with `O(T)` work is enough. A general sort would do several passes for the same result.
- **What happens to efficiency when one expert gets most of the tokens?** On one GPU, little happens if you launch by row tiles, because a big group simply has more tiles. What suffers is the small groups: a tile with 3 of 32 rows filled costs as much as a full one. Across GPUs the expert's owner becomes the slowest rank and everyone waits for it.
- **How does expert parallelism move tokens between GPUs, and what does it cost?** With an all-to-all before the experts and another after them. Each token's hidden vector travels to its expert's GPU and back, so the traffic is about `2 × tokens × hidden size × bytes per value`, and the exchange waits for the most loaded pair.
