// GPU_GYM_STARTER
#include <cuda_runtime.h>

// Sort the pairs (keys[i], values[i]) by key, ascending and stable, into keys_out and values_out.
// Keys are in [0, 2^31). You can allocate scratch memory with cudaMalloc and launch as many kernels as you like.
__global__ void scatter_kernel(const int* keys, const int* values, int* keys_dst, int* values_dst,
                               const int* start, int N, int shift) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
    }
}

extern "C" void solve(const int* keys, const int* values, int* keys_out, int* values_out, int N) {
    // for shift in 0, 8, 16, 24: histogram the digit, scan, scatter (ping-pong between two buffers).
    cudaDeviceSynchronize();
}
