#### The idea
The loop in the middle is right. All four bugs are at a border: between matrix and padding, between one step and the next, or
between the last full tile and what is left.

#### The fixed kernel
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

#### What each bug does

| Bug | What you see | Why |
|---|---|---|
| `N / T` and `M / T` blocks | small matrices are not computed at all, and larger ones lose their last rows and columns | integer division rounds down; `(N + T - 1) / T` rounds up |
| `A[row * N + ...]` | right for square matrices, wrong as soon as `K` differs from `N` | a row of `A` has `K` elements |
| cells outside the matrix are skipped, not set to 0 | wrong when `K` is not a multiple of 32 | the cell still holds the value of the previous step, and the sum adds it again |
| no barrier after the sum | wrong now and then, on large sizes | a fast warp overwrites the tile while a slow one still reads it |

#### What it costs
The same as the tiled kernel in `matmul`. The second barrier is not optional, so do not count it as overhead that you could remove.

#### Pitfalls
- Testing only square sizes. Every stride bug in a matmul passes them.
- Fixing the padding with an `if` around the sum. It works, but it puts a branch into the hottest loop. A 0 in the tile costs
  nothing there.
- Taking a test that passes once as proof that the barrier is not needed.

#### Follow-up answers

- **Pick the smallest set of shapes that would have caught all four bugs.** Two can be enough: one shape with three different sizes that are not multiples of 32, such as `17x13 @ 13x19`, and one large shape with many steps along `K`, such as `200x129 @ 129x333`. The first finds the block count and the stride. The second adds the stale cells and gives the race a chance to show. The race still depends on timing, so also run it several times.
- **The padding cells must hold 0. Is it enough to write 0 into only one of the two tiles?** For the sum it is: past the end of `K`, a product is 0 if either factor is. But the other tile must not read past the end of its matrix to fill the cell, so it needs the bounds check in any case, and then the 0 is free.
- **Where could you put a barrier so that this kernel hangs, and what would you see?** Inside a branch that only some threads take, for example `if (row < M) __syncthreads();`. The threads in the branch wait for the others, and the others wait at a different place or for a shuffle that never completes. The result is undefined: sometimes wrong values, sometimes a GPU at 100 percent that never returns until the process is killed. The rule is that all threads of a block reach the same barriers, the same number of times.
