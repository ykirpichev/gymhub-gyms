#include <cuda_runtime.h>

// CSR matrix: the nonzeros of row r are p in [row_ptr[r], row_ptr[r + 1]), at column col_idx[p] with
// value values[p]. row_ptr and col_idx hold whole numbers stored as floats. y[r] = sum values[p] * x[col].
__global__ void spmv_kernel(const float* row_ptr, const float* col_idx, const float* values,
                            const float* x, float* y, int rows) {
    // Your code: which element(s) this thread owns, the bounds check, and the work.
}

extern "C" void solve(const float* row_ptr, const float* col_idx, const float* values,
                      const float* x, float* y, int rows, int cols, int nnz) {
    // Your code: choose the block size and a grid that covers the whole problem, launch the kernel(s)
    // with <<<grid, block>>>, then wait for them with cudaDeviceSynchronize().
}
