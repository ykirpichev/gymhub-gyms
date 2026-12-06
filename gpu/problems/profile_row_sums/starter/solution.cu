#include <cuda_runtime.h>

// out[r] = X[r][0] + X[r][1] + ... + X[r][cols - 1], X row-major rows x cols.
//
// This kernel is CORRECT, and `test` shows it: every case matches. It is also far too slow. Benchmark it with
// the profile box ticked (or `gpu-gym bench profile_row_sums --profile`), read what Nsight Compute reports,
// and change it until `test` says "target met": at most 2x the time of torch.sum on the same GPU.
__global__ void row_sums_kernel(const float* X, float* out, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;  // one thread per row
    if (row >= rows) return;
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
        sum += X[(size_t)row * cols + c];
    }
    out[row] = sum;
}

extern "C" void solve(const float* X, float* out, int rows, int cols) {
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    row_sums_kernel<<<blocks, threads>>>(X, out, rows, cols);
    cudaDeviceSynchronize();
}
