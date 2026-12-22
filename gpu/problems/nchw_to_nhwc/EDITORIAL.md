#### The idea
Per image, NCHW → NHWC is the transpose of a `C × P` matrix (`P = H·W`). Stage tiles through shared memory so that
global memory is read along rows of the input and written along rows of the output; pick a second, simpler kernel
when `C` is small.

#### A solution
```cuda
#define TILE 32

// One block moves TILE channels x TILE pixels. Each of its 256 threads moves 4 elements.
__global__ void tiled_kernel(const float* X, float* Y, int C, int P) {
    __shared__ float tile[TILE][TILE + 1];                  // +1: a column read hits 32 different banks
    const float* x = X + (size_t)blockIdx.z * C * P;
    float* y = Y + (size_t)blockIdx.z * C * P;
    int p0 = blockIdx.x * TILE, c0 = blockIdx.y * TILE, tx = threadIdx.x;
    for (int j = threadIdx.y; j < TILE; j += blockDim.y)    // read along a channel row: coalesced
        if (c0 + j < C && p0 + tx < P) tile[j][tx] = x[(size_t)(c0 + j) * P + p0 + tx];
    __syncthreads();
    for (int j = threadIdx.y; j < TILE; j += blockDim.y)    // write along a pixel row: coalesced
        if (p0 + j < P && c0 + tx < C) y[(size_t)(p0 + j) * C + c0 + tx] = tile[tx][j];
}

// Small C: one thread per pixel, the channels in a register loop.
__global__ void few_channels_kernel(const float* X, float* Y, int N, int C, int P) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // pixel index over the whole batch
    if (i >= (size_t)N * P) return;
    size_t n = i / P, p = i % P;
    const float* x = X + n * C * P + p;
    float* y = Y + i * C;
    for (int c = 0; c < C; c++) y[c] = x[(size_t)c * P];
}

extern "C" void solve(const float* X, float* Y, int N, int C, int H, int W) {
    int P = H * W;
    if (C <= 8) {
        size_t total = (size_t)N * P;
        few_channels_kernel<<<(unsigned)((total + 255) / 256), 256>>>(X, Y, N, C, P);
    } else {
        dim3 grid((P + TILE - 1) / TILE, (C + TILE - 1) / TILE, N);
        tiled_kernel<<<grid, dim3(TILE, 8)>>>(X, Y, C, P);
    }
    cudaDeviceSynchronize();
}
```

`grid.z` is limited to 65,535, which is plenty for a batch dimension.

#### What it costs
8 bytes per element of compulsory traffic, so the target is the copy peak. The naive kernel reads 32 sectors per
warp request instead of 4. The tiled kernel reads and writes 4 sectors per request. Times on a Jetson Orin:

| Version | Time | Share of the copy peak |
| --- | --- | --- |
| One thread per output element | 19.6 ms | 19% |
| Tiles, 1024 threads that move one element each | 15.4 ms | 24% |
| Tiles, 256 threads that move four elements each | 8.0 ms | 47% |

The last two differ only in the block size. A thread that issues four loads before the barrier keeps more of them in flight, and
there are a quarter of the threads to start.

#### Pitfalls
- 32-bit overflow in flat indices: `N·C·H·W` reaches 2³¹ for batches that are not unusual.
- Forgetting one of the two edge guards: the tile is ragged in both directions, and after the swap of roles the
  guards swap too.
- Reading `tile[tx][ty]` from an unpadded tile: a 32-way bank conflict that the bench shows as a memory rate stuck
  around half of what it should be.
- Using the tiled kernel for `C = 3`: 29 of 32 rows of every tile are empty, so most threads do nothing.

#### Follow-up answers

- **Why is the naive kernel slow on the read side but not on the write side? What if you index threads by input element instead?** Threads are numbered along the output, so a warp writes 32 consecutive channels of one pixel, which coalesces, and reads the same pixel from 32 planes, `H·W` floats apart. Numbering threads by input element swaps the problem: the reads coalesce and the writes scatter.
- **How does the best tile shape change between `C = 3` and `C = 1024`?** With 3 channels a square tile is mostly empty, so make it 3 rows by many pixels, or use one thread per pixel that moves all 3 values. With 1024 channels both directions are long, and a square tile of 32 × 32 or 64 × 64 coalesces both.
- **Where do bank conflicts appear in your shared-memory tile, and how did you remove them?** On the side that walks down a column of the tile: with 32 columns, all 32 lanes hit the same bank. Padding each row to 33 floats shifts every row by one bank, so the 32 addresses fall in 32 different banks.
