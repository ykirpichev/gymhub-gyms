#include <cuda_runtime.h>
#define CHUNK 64

// How many of the first d merged elements come from A (ties: A first).
__device__ int split(const float* A, int NA, const float* B, int NB, long long d) {
    long long lo = d > NB ? d - NB : 0;
    long long hi = d < NA ? d : NA;
    while (lo < hi) {
        long long mid = (lo + hi) / 2;
        if (A[mid] <= B[d - mid - 1]) lo = mid + 1;
        else hi = mid;
    }
    return (int)lo;
}

__global__ void merge_kernel(const float* A, const float* B, float* C, int NA, int NB) {
    long long total = (long long)NA + NB;
    long long d0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * CHUNK;
    if (d0 >= total) return;
    long long d1 = d0 + CHUNK < total ? d0 + CHUNK : total;
    int i = split(A, NA, B, NB, d0);
    int j = (int)(d0 - i);
    for (long long d = d0; d < d1; d++) {
        bool take_a = j >= NB || (i < NA && A[i] <= B[j]);
        C[d] = take_a ? A[i++] : B[j++];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int NA, int NB) {
    long long total = (long long)NA + NB;
    long long threads = (total + CHUNK - 1) / CHUNK;
    merge_kernel<<<(unsigned)((threads + 255) / 256), 256>>>(A, B, C, NA, NB);
    cudaDeviceSynchronize();
}
