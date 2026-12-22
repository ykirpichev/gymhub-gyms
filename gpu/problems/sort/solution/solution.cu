#include <cuda_runtime.h>
#define LOG_CHUNK 11
#define CHUNK (1 << LOG_CHUNK)      // 2048 floats: 8 KB of shared memory
#define THREADS (CHUNK / 2)         // one thread per pair

// Element i's partner at this stride is i + stride. Runs of `size` alternate direction: bit `size` of the
// element's global index says which way its run is sorted.
__device__ void compare_swap(float& a, float& b, bool ascending) {
    if ((a > b) == ascending) { float t = a; a = b; b = t; }
}

__device__ int first_of_pair(int t, int stride) { return 2 * stride * (t / stride) + t % stride; }

// Strides below CHUNK stay inside an aligned chunk, so one block runs them all in shared memory.
__device__ void chunk_stages(float* s, size_t base, size_t size, int first_stride) {
    for (int stride = first_stride; stride > 0; stride >>= 1) {
        int i = first_of_pair(threadIdx.x, stride);
        compare_swap(s[i], s[i + stride], ((base + i) & size) == 0);
        __syncthreads();
    }
}

// size == 0: sort the chunk from scratch (sizes 2 .. CHUNK). Otherwise: the last LOG_CHUNK strides of `size`.
__global__ void chunk_kernel(float* buf, size_t size) {
    __shared__ float s[CHUNK];
    size_t base = (size_t)blockIdx.x * CHUNK;
    int t = threadIdx.x;
    s[t] = buf[base + t];
    s[t + THREADS] = buf[base + t + THREADS];
    __syncthreads();
    if (size == 0) {
        for (int run = 2; run <= CHUNK; run <<= 1) chunk_stages(s, base, run, run / 2);
    } else {
        chunk_stages(s, base, size, CHUNK / 2);
    }
    buf[base + t] = s[t];
    buf[base + t + THREADS] = s[t + THREADS];
}

// One stride that is too long for a chunk: a full pass over global memory.
__global__ void global_step(float* buf, size_t size, size_t stride) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t i = 2 * stride * (t / stride) + t % stride;
    float a = buf[i], b = buf[i + stride];
    if ((a > b) == ((i & size) == 0)) { buf[i] = b; buf[i + stride] = a; }
}

__global__ void pad_kernel(const float* A, float* buf, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    buf[i] = i < N ? A[i] : INFINITY;
}

extern "C" void solve(const float* A, float* B, int N) {
    size_t n = CHUNK;                                   // the next power of two, at least one chunk
    while (n < (size_t)N) n *= 2;
    float* buf;
    cudaMalloc(&buf, n * sizeof(float));
    pad_kernel<<<n / 256, 256>>>(A, buf, N);
    chunk_kernel<<<n / CHUNK, THREADS>>>(buf, 0);
    for (size_t size = 2 * CHUNK; size <= n; size *= 2) {
        for (size_t stride = size / 2; stride >= CHUNK; stride /= 2)
            global_step<<<n / 512, 256>>>(buf, size, stride);
        chunk_kernel<<<n / CHUNK, THREADS>>>(buf, size);
    }
    cudaMemcpy(B, buf, (size_t)N * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    cudaFree(buf);
}
