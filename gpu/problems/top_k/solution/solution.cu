#include <cuda_runtime.h>
#define MAXK 64
#define THREADS 64

__global__ void topk_kernel(const float* X, float* Y, int cols, int k) {
    __shared__ float cand[THREADS * MAXK];                  // 16 KB
    const float* x = X + (size_t)blockIdx.x * cols;
    float best[MAXK];                                       // descending
    int n = 0;
    for (int c = threadIdx.x; c < cols; c += THREADS) {
        float v = x[c];
        if (n == k && v <= best[k - 1]) continue;           // the common case
        int p = n < k ? n++ : k - 1;                        // full: replace the smallest
        while (p > 0 && best[p - 1] < v) { best[p] = best[p - 1]; --p; }
        best[p] = v;
    }
    for (int i = 0; i < MAXK; ++i) cand[threadIdx.x * MAXK + i] = i < n ? best[i] : -INFINITY;
    __syncthreads();
    for (int size = 2; size <= THREADS * MAXK; size <<= 1)  // bitonic sort, descending
        for (int stride = size / 2; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < THREADS * MAXK; i += THREADS) {
                int j = i ^ stride;
                if (j > i) {
                    bool desc = (i & size) == 0;
                    float a = cand[i], b = cand[j];
                    if ((a < b) == desc) { cand[i] = b; cand[j] = a; }
                }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < k; i += THREADS) Y[(size_t)blockIdx.x * k + i] = cand[i];
}

extern "C" void solve(const float* X, float* Y, int rows, int cols, int k) {
    topk_kernel<<<rows, THREADS>>>(X, Y, cols, k);
    cudaDeviceSynchronize();
}
