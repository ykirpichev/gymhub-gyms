#### The idea
A naive kernel makes either the reads or the writes strided by a whole row. Stage a 32 × 32 tile in shared
memory: read it along rows of `A`, write it along rows of `C`, and do the turn in fast on-chip memory. Pad the tile
to 33 columns so reading a column of the tile does not hit one bank 32 times.

#### A solution
```cuda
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
```

#### What it costs
8 bytes per element, no math: the target is a plain copy's bandwidth. On a Jetson Orin the naive kernel
reaches 8% of it (30 ms), whether its reads or its writes are scattered, and the tiled one 51% (4.7 ms).

#### Pitfalls
- Dropping the `__syncthreads()`: threads read tile entries other threads have not written yet.
- Swapping the block indices for the write but not the thread indices (or the reverse). Check on a non-square case:
  `M != N` catches most index mistakes.
- `[32][32]`: correct, but every column read of the tile is a 32-way bank conflict.

#### Follow-up answers

- **Why is the naive version slow even though it reads every element once?** Either its reads or its writes jump by a whole row from lane to lane, so one warp instruction touches 32 sectors and uses 4 bytes of each 32. The elements are read once, but most of the moved bytes are wasted.
- **Why `[32][33]` and not `[32][32]`? Which accesses conflict without the padding?** Shared memory has 32 banks, assigned by address in 4-byte steps. In a `[32][32]` tile, all elements of a column share a bank, so the 32 lanes that read a column are served one at a time. The extra column shifts each row by one bank.
- **How would you handle a matrix whose sides are not multiples of 32?** Round the grid up in both directions and guard each access: load only if the source row and column exist, store only if the destination exists. Keep `__syncthreads()` outside the guards. The guards use `M` and `N` in swapped roles on the two sides.
