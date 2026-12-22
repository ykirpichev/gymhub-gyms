#### The idea
Rows have different lengths. One thread per row (*scalar CSR*) is simple but uncoalesced and unbalanced. One warp
per row (*vector CSR*) reads each row's nonzeros contiguously and reduces with shuffles; it is the better default
unless rows are very short.

#### A solution
```cuda
__device__ float warp_sum(float v) {          // lane 0 ends up with the warp's total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__global__ void spmv_warp(const float* row_ptr, const float* col_idx, const float* values,
                          const float* x, float* y, int rows) {
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    int begin = (int)row_ptr[r], end = (int)row_ptr[r + 1];
    float s = 0.0f;
    for (int p = begin + lane; p < end; p += 32) s += values[p] * x[(int)col_idx[p]];
    s = warp_sum(s);
    if (lane == 0) y[r] = s;                 // an empty row writes 0
}

extern "C" void solve(const float* row_ptr, const float* col_idx, const float* values,
                      const float* x, float* y, int rows, int cols, int nnz) {
    spmv_warp<<<(rows + 7) / 8, 256>>>(row_ptr, col_idx, values, x, y, rows);    // 8 warps, so 8 rows, per block
    cudaDeviceSynchronize();
}
```

#### What it costs
About 12 bytes per nonzero (value, column index, a gathered `x`) for 2 FLOPs: firmly memory-bound. The gather of `x`
is irregular; it is fast when the column indices of nearby rows overlap (L1/L2 hits) and slow when they are random.

Times on a Jetson Orin:

| Version | Time | Against PyTorch |
| --- | --- | --- |
| One thread per row | 23.7 ms | 0.70x |
| One warp per row | 15.2 ms | 1.13x |

Both stay below 10% of the copy bandwidth. The scattered reads of `x` and the lanes that short rows leave idle are what is left.

#### Pitfalls
- Empty rows must still write `y[r] = 0`; `y` is not zeroed for you.
- A few very long rows (power-law graphs) leave one warp working while others idle. Fixes: split long rows across
  several warps, or a merge-path scheme that splits the nonzeros evenly.
- Duplicate column indices in a row are legal: they just add.

#### Follow-up answers

- **One thread per row, or one warp per row? Which is better for short rows, and for long ones?** For rows of a few nonzeros, one thread per row: a warp would leave most lanes idle. For long rows, one warp per row: the loads of values and column indices coalesce and 32 lanes share the work. Libraries choose from the average row length.
- **How would you handle a matrix with a few rows of a million entries?** Do not bind rows to threads. Split the nonzeros evenly, with a merge-path split over the combined list of row ends and nonzeros, and fix up the rows that cross a boundary by adding partial sums. A simpler step is to send the few huge rows to a separate kernel that gives each of them many blocks.
- **Where do sparse matrix-vector products appear in ML? (Graph neural networks, sparse attention, pruned weights.)** In graph neural networks, where the adjacency matrix multiplies node features (usually many vectors at once, SpMM); in recommendation models with sparse features; and in pruned layers, where it pays only at high sparsity, because dense kernels move data so much more efficiently.
