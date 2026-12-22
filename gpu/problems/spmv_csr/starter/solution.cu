#include <cuda_runtime.h>

// CSR matrix: the nonzeros of row r are p in [row_ptr[r], row_ptr[r + 1]), at column col_idx[p] with
// value values[p]. row_ptr and col_idx hold whole numbers stored as floats. y[r] = sum values[p] * x[col].
__global__ void spmv_kernel(const float* row_ptr, const float* col_idx, const float* values,
                            const float* x, float* y, int rows) {
    // Your code:
    // 1. Find the row this thread works on, and where its entries start and end.
    //    Convert the indices with (int).
    // 2. Add up values[p] * x[column of p] over those entries. An empty row gives 0,
    //    which must be written too.
    // 3. When that passes, give long rows more than one thread.
}

extern "C" void solve(const float* row_ptr, const float* col_idx, const float* values,
                      const float* x, float* y, int rows, int cols, int nnz) {
    // Your code:
    // 1. Launch enough blocks for all rows.
    // 2. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
