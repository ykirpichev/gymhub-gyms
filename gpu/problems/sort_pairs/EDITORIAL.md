#### The idea
Four stable passes of histogram, scan and scatter over 8-bit digits. A pair's destination is the start of its digit's
bucket, plus the pairs with that digit in earlier blocks, plus its rank among equal digits inside its own block.

#### A solution
The version below is the simplest one that is correct, stable and fully on the GPU. It passes the tests, but it is not a
fast sort; the version after it is about twice as fast.

```cuda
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
```

#### A faster version
Each thread now handles 16 keys, so the table of counts is 16 times smaller. Ranks come from `__match_any_sync` and one row of
counters per warp, not from comparing with every earlier thread. On a Jetson Orin it takes about 205 ms against 390 ms for the
kernel above.

```cuda
#define WARPS 8
#define PER_LANE 16                              // keys per thread
#define KEYS (WARPS * 32 * PER_LANE)             // 4096 keys per block
#define RADIX 256

__device__ int digit_of(int key, int shift) { return ((unsigned)key >> shift) & 255u; }

// hist[b * RADIX + d] = number of keys of block b whose digit is d.
__global__ void hist_kernel(const int* keys, int* hist, int N, int shift) {
    __shared__ int local[RADIX];
    local[threadIdx.x] = 0;
    __syncthreads();
    for (int r = 0; r < PER_LANE; ++r) {
        int i = blockIdx.x * KEYS + r * 256 + threadIdx.x;
        if (i < N) atomicAdd(&local[digit_of(keys[i], shift)], 1);
    }
    __syncthreads();
    hist[blockIdx.x * RADIX + threadIdx.x] = local[threadIdx.x];
}

// Turns hist into start: keys with a smaller digit anywhere + keys with digit d in earlier blocks.
__global__ void start_kernel(int* hist, int blocks) {
    __shared__ int total[RADIX], bucket[RADIX];
    int d = threadIdx.x, running = 0;
    for (int b = 0; b < blocks; ++b) {
        int c = hist[b * RADIX + d];
        hist[b * RADIX + d] = running;
        running += c;
    }
    total[d] = running;
    __syncthreads();
    if (d == 0) for (int k = 0, acc = 0; k < RADIX; ++k) { bucket[k] = acc; acc += total[k]; }
    __syncthreads();
    for (int b = 0; b < blocks; ++b) hist[b * RADIX + d] += bucket[d];
}

__global__ void scatter_kernel(const int* keys, const int* values, int* keys_dst, int* values_dst,
                               const int* start, int N, int shift) {
    __shared__ int count[WARPS][RADIX];          // keys with digit d seen so far by each warp
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int base = blockIdx.x * KEYS + warp * 32 * PER_LANE + lane;      // each warp owns 512 neighbouring keys
    int key[PER_LANE], rank[PER_LANE];
    for (int e = threadIdx.x; e < WARPS * RADIX; e += blockDim.x) ((int*)count)[e] = 0;
    __syncthreads();
    for (int r = 0; r < PER_LANE; ++r) {
        int i = base + r * 32;
        key[r] = i < N ? keys[i] : -1;
        int d = i < N ? digit_of(key[r], shift) : RADIX;             // RADIX: no key here
        unsigned same = __match_any_sync(0xffffffff, d);             // the lanes that hold the same digit
        int before = __popc(same & ((1u << lane) - 1));
        if (d == RADIX) continue;
        rank[r] = count[warp][d] + before;
        __syncwarp(same);
        if (before == 0) count[warp][d] += __popc(same);             // one lane updates for the group
        __syncwarp(same);
    }
    __syncthreads();
    int d = threadIdx.x, running = start[blockIdx.x * RADIX + d];    // 256 threads, one digit each
    for (int w = 0; w < WARPS; ++w) { int c = count[w][d]; count[w][d] = running; running += c; }
    __syncthreads();
    for (int r = 0; r < PER_LANE; ++r) {
        int i = base + r * 32;
        if (i >= N) break;
        int dst = count[warp][digit_of(key[r], shift)] + rank[r];
        keys_dst[dst] = key[r];
        values_dst[dst] = values[i];
    }
}

extern "C" void solve(const int* keys, const int* values, int* keys_out, int* values_out, int N) {
    int blocks = (N + KEYS - 1) / KEYS;
    int *tmp_k, *tmp_v, *table;
    cudaMalloc(&tmp_k, (size_t)N * sizeof(int));
    cudaMalloc(&tmp_v, (size_t)N * sizeof(int));
    cudaMalloc(&table, (size_t)blocks * RADIX * sizeof(int));
    const int *src_k = keys, *src_v = values;
    for (int pass = 0; pass < 4; ++pass) {
        int* dst_k = pass % 2 ? keys_out : tmp_k;                    // passes 1 and 3 land in the outputs
        int* dst_v = pass % 2 ? values_out : tmp_v;
        hist_kernel<<<blocks, 256>>>(src_k, table, N, 8 * pass);
        start_kernel<<<1, RADIX>>>(table, blocks);
        scatter_kernel<<<blocks, 256>>>(src_k, src_v, dst_k, dst_v, table, N, 8 * pass);
        src_k = dst_k;
        src_v = dst_v;
    }
    cudaDeviceSynchronize();
    cudaFree(tmp_k); cudaFree(tmp_v); cudaFree(table);
}
```

#### What it costs
Per pass: keys read twice, values once, both written once; four passes. The histogram table is as large as the keys
(one row of 256 counts per 256 keys), and `start_kernel` walks it with only 256 threads: the faster
version fixes the first by giving each thread 16 keys. A real parallel scan of the table is the next step. After that, cut
sweeps: all histograms in one initial read, skip passes whose digit is constant, and finally the single-pass scatter
with look-back that `cub::DeviceRadixSort` uses.

The scatter writes to 256 moving cursors, so its stores do not coalesce well; this is inherent to radix sort and is
why wider digits (fewer passes) stop paying beyond 8 bits.

#### Pitfalls
- An unstable scatter passes the keys-only check of a plain sort but fails here, already on the 6-pair example.
- `keys[i] >> shift` on a signed `int` is an arithmetic shift: cast to `unsigned` first.
- Losing track of the ping-pong: with an even number of passes that start from the inputs, the last pass must write
  the outputs. If you skip a pass, the parity changes.
- Threads past `N` in the last block must not vote in the rank loop: give them a digit of −1.

#### Follow-up answers

- **Why must each pass be stable? What breaks if the scatter uses racing `atomicAdd`s on the cursors?** The pass on digit 2 must keep the order that the pass on digit 1 produced among equal digits, otherwise the earlier work is lost. Racing atomics hand out slots in arrival order, so equal digits get shuffled, and the final array is not sorted at all once keys have more than one digit.
- **How many times does your sort read and write the data, and how would you reduce that?** In this version each of four passes reads the keys twice and the values once, and writes both. You can compute all four histograms in one initial sweep, skip a pass in which every key has the same digit, and use the one-sweep scatter, in which blocks pass offsets along instead of running a separate count and scan.
- **When would you sort `(key, index)` pairs and gather a large payload at the end instead of moving it every pass?** When the payload is larger than a few words. Moving `P` bytes in each of four passes costs `8P` of traffic per element, while sorting 4-byte indices and gathering once costs a fixed amount plus `2P`. The gather is random access, so for payloads of 4 to 8 bytes moving them along is usually better.
