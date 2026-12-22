#include <cuda_runtime.h>
__global__ void swiglu_kernel(const float* X, float* Y, int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * cols) return;
    size_t r = idx / cols, c = idx % cols;
    const float* x = X + r * 2 * cols;
    float g = x[c], u = x[cols + c];
    Y[idx] = g / (1.0f + expf(-g)) * u;
}

extern "C" void solve(const float* X, float* Y, int rows, int cols) {
    size_t n = (size_t)rows * cols;
    swiglu_kernel<<<(n + 255) / 256, 256>>>(X, Y, rows, cols);
    cudaDeviceSynchronize();
}
