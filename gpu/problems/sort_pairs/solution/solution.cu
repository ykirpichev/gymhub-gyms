#include <cuda_runtime.h>
#define BLOCK 256
#define RADIX 256

// hist[b * RADIX + d] = number of keys of block b whose digit is d.
__global__ void hist_kernel(const int* keys, int* hist, int N, int shift) {
    __shared__ int local[RADIX];
    local[threadIdx.x] = 0;                                   // BLOCK == RADIX: one bin per thread
    __syncthreads();
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) atomicAdd(&local[((unsigned)keys[i] >> shift) & 255u], 1);
    __syncthreads();
    hist[blockIdx.x * RADIX + threadIdx.x] = local[threadIdx.x];
}

// Turns hist into start: start[b][d] = keys with a smaller digit anywhere + keys with digit d in blocks < b.
// One thread per digit walks down the blocks; then a 256-entry scan across digits is added to every row.
__global__ void start_kernel(int* hist, int* digit_total, int blocks) {
    int d = threadIdx.x;
    int running = 0;
    for (int b = 0; b < blocks; b++) {
        int c = hist[b * RADIX + d];
        hist[b * RADIX + d] = running;                        // exclusive scan along the block axis
        running += c;
    }
    digit_total[d] = running;
    __syncthreads();
    __shared__ int bucket[RADIX];
    if (d == 0) {                                             // tiny: 256 values, one thread
        int acc = 0;
        for (int k = 0; k < RADIX; k++) { bucket[k] = acc; acc += digit_total[k]; }
    }
    __syncthreads();
    for (int b = 0; b < blocks; b++) hist[b * RADIX + d] += bucket[d];
}

__global__ void scatter_kernel(const int* keys, const int* values, int* keys_dst, int* values_dst,
                               const int* start, int N, int shift) {
    __shared__ int digit[BLOCK];
    int i = blockIdx.x * BLOCK + threadIdx.x;
    int mine = i < N ? (int)(((unsigned)keys[i] >> shift) & 255u) : -1;
    digit[threadIdx.x] = mine;
    __syncthreads();
    if (mine < 0) return;
    int rank = 0;
    for (int u = 0; u < threadIdx.x; u++) rank += (digit[u] == mine);   // earlier threads, same digit
    int dst = start[blockIdx.x * RADIX + mine] + rank;
    keys_dst[dst] = keys[i];
    values_dst[dst] = values[i];
}

extern "C" void solve(const int* keys, const int* values, int* keys_out, int* values_out, int N) {
    int blocks = (N + BLOCK - 1) / BLOCK;
    int *tmp_k, *tmp_v, *table, *digit_total;
    cudaMalloc(&tmp_k, (size_t)N * sizeof(int));
    cudaMalloc(&tmp_v, (size_t)N * sizeof(int));
    cudaMalloc(&table, (size_t)blocks * RADIX * sizeof(int));
    cudaMalloc(&digit_total, RADIX * sizeof(int));

    const int* src_k = keys;
    const int* src_v = values;
    for (int pass = 0; pass < 4; pass++) {
        int* dst_k = (pass % 2 == 0) ? tmp_k : keys_out;      // passes 1 and 3 land in the outputs
        int* dst_v = (pass % 2 == 0) ? tmp_v : values_out;
        hist_kernel<<<blocks, BLOCK>>>(src_k, table, N, 8 * pass);
        start_kernel<<<1, RADIX>>>(table, digit_total, blocks);
        scatter_kernel<<<blocks, BLOCK>>>(src_k, src_v, dst_k, dst_v, table, N, 8 * pass);
        src_k = dst_k;
        src_v = dst_v;
    }
    cudaDeviceSynchronize();
    cudaFree(tmp_k); cudaFree(tmp_v); cudaFree(table); cudaFree(digit_total);
}
