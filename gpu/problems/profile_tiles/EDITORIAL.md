#### What is wrong with the starter
In the inner loop, `y` and `k` are the same for a whole warp and `x` runs from 0 to 31.

| Load | Word that thread `x` reads | Banks used | Cycles |
|---|---|---|---|
| `As[y][k]` | `y * 32 + k`, the same for all | 1, but it is one word for everybody | 1 |
| `Bs[x][k]` | `x * 32 + k` | all in bank `k` | 32 |

Walking along a row helps a CPU, because one thread reads the neighbours one after another. In a warp, 32 threads read at once,
and here they all queue at the same bank.

#### The fix
Store the tile the way it is in global memory, with `x` as the last index:

```cuda
#define T 32

__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int row = blockIdx.y * T + threadIdx.y, col = blockIdx.x * T + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[threadIdx.y][threadIdx.x] = (row < M && k0 + threadIdx.x < K) ? A[(size_t)row * K + k0 + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (k0 + threadIdx.y < K && col < N) ? B[(size_t)(k0 + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[(size_t)row * N + col] = acc;
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(T, T), blocks((N + T - 1) / T, (M + T - 1) / T);
    matmul_tiled<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

Now thread `x` reads word `k * 32 + x`: 32 neighbours, 32 banks, one cycle.

#### What it costs
On a Jetson Orin the benchmark goes from 390 ms to 104 ms. The arithmetic, the global loads and the barriers are the same in both,
so the whole difference is time that warps waited for shared memory.

#### Pitfalls
- Fixing only one of the two lines. The tile is then filled one way and read the other way, and the result is wrong.
- Looking only at global memory because "that is always the bottleneck". The bench line `memory` was near 0 percent of the copy
  peak here, which says that the time goes somewhere else.
- Assuming the same rule for wider types. A `double` or a `float4` covers several banks, so count in 4-byte words.

#### Follow-up answers

- **Which of the two loads in the inner loop conflicts, and how many cycles does each take?** `Bs[x][k]`. Its 32 words are 32 apart, so they share one bank and need 32 cycles. `As[y][k]` is one word for the whole warp and takes one cycle.
- **There are two fixes: another layout, or one extra column of padding. Why does the padding work?** With `Bs[32][33]`, thread `x` reads word `x * 33 + k`. Modulo 32 that is `x + k`, which is different for every `x`. On a Jetson Orin the padded version is as fast as the other layout, 106 ms, for 128 more bytes of shared memory. Padding is the right tool when a tile is read by rows in one place and by columns in another.
- **Why is there no conflict when all 32 threads read the same word?** The bank reads the word once and the hardware sends it to every thread that asked for it. A conflict needs different words in the same bank.
