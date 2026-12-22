#### The idea
Merge path: the first `d` outputs are a prefix of `A` and a prefix of `B`, and a binary search on the diagonal
`i + j = d` finds the two lengths. Cut the output into equal chunks, search once per chunk, merge sequentially inside.

#### A solution
```cuda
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
```

Check the bounds of the search: `mid < hi <= NA`, and `d - mid - 1` lies in `[0, NB)` because `mid >= d - NB` and
`mid < d`.

#### A faster version
Merge path twice: once in global memory to find the block's 2,048 outputs, and once in shared memory for each thread's 8.
All global loads and stores now go to neighbours. On a Jetson Orin it takes about 11.5 ms. The kernel above takes 90 ms, and
the ranking version from the statement 34 ms.

```cuda
#define THREADS 256
#define EACH 8                       // outputs per thread
#define CHUNK (THREADS * EACH)       // so a block writes 2048 outputs

// How many of the first d merged elements come from A (ties: A first).
__device__ int split(const float* A, int NA, const float* B, int NB, long long d) {
    long long lo = d > NB ? d - NB : 0, hi = d < NA ? d : NA;
    while (lo < hi) {
        long long mid = (lo + hi) / 2;
        if (A[mid] <= B[d - mid - 1]) lo = mid + 1;
        else hi = mid;
    }
    return (int)lo;
}

__global__ void merge_kernel(const float* A, const float* B, float* C, int NA, int NB) {
    __shared__ float s[CHUNK];                                 // the block's part of A, then its part of B
    __shared__ int cut[2];
    const long long total = (long long)NA + NB, d0 = (long long)blockIdx.x * CHUNK;
    const int size = (int)min((long long)CHUNK, total - d0), t = threadIdx.x;

    if (t < 2) cut[t] = split(A, NA, B, NB, d0 + t * size);    // two searches in global memory per block
    __syncthreads();
    const int a0 = cut[0], na = cut[1] - cut[0], nb = size - na;
    const long long b0 = d0 - a0;
    for (int e = t; e < size; e += THREADS) s[e] = e < na ? A[a0 + e] : B[b0 + e - na];
    __syncthreads();

    const float *a = s, *b = s + na;                           // everything else happens in shared memory
    int d = t * EACH;
    float out[EACH];
    int n = max(0, min(EACH, size - d));
    if (n > 0) {
        int i = split(a, na, b, nb, d), j = d - i;
        for (int e = 0; e < n; ++e) {
            bool take_a = j >= nb || (i < na && a[i] <= b[j]);
            out[e] = take_a ? a[i++] : b[j++];
        }
    }
    __syncthreads();
    for (int e = 0; e < n; ++e) s[d + e] = out[e];             // back through shared memory, so the stores coalesce
    __syncthreads();
    for (int e = t; e < size; e += THREADS) C[d0 + e] = s[e];
}

extern "C" void solve(const float* A, const float* B, float* C, int NA, int NB) {
    long long total = (long long)NA + NB;
    merge_kernel<<<(unsigned)((total + CHUNK - 1) / CHUNK), THREADS>>>(A, B, C, NA, NB);
    cudaDeviceSynchronize();
}
```

#### What it costs
8 bytes per element of compulsory traffic. In the first version each thread writes 64 consecutive floats on its own, so a
warp's store touches 32 different places: the kernel is latency-bound, not bandwidth-bound. That is why it can lose to
ranking, which does more work, but where the 32 lanes of a warp write close together. The faster version has both: little
work and dense loads and stores.

#### Pitfalls
- `<` instead of `<=` in the search or in the merge loop: with ties between `A` and `B`, two threads disagree about
  where a chunk starts, and an element is written twice while another is lost.
- Reading `A[i]` when `i == NA` (or `B[j]` when `j == NB`): test the bounds before the comparison.
- `NA + NB` and `t * CHUNK` overflow `int` for large inputs: compute diagonals in 64 bits.
- Splitting `A` evenly and binary-searching into `B` looks similar but is not balanced: with all of `B` between two
  elements of `A`, one thread gets all of `B`.

#### Follow-up answers

- **Why does the diagonal search need only `O(log(min(NA, NB)))` steps?** On a diagonal, the number of elements taken from `A` lies between `max(0, d - NB)` and `min(d, NA)`. That range has at most `min(NA, NB) + 1` values, and each comparison halves it.
- **How does the tie rule make the result stable, and where would the wrong rule show up?** On ties, `A`'s elements go first, in the search and in the merge loop alike. If the two disagree, a tie that falls on a chunk boundary is written twice or lost. With bare keys a consistent but reversed rule goes unnoticed; with payloads it breaks stability.
- **How would you use this merge to build a full sort? To balance a CSR SpMV with a few huge rows?** Sort chunks inside blocks, then merge neighbouring runs, doubling the run length each round; merge path keeps every thread's share equal. For CSR, merge the list of row ends with the numbers `0 .. nnz - 1`: equal pieces of that path hold equal amounts of rows plus nonzeros, so a huge row is simply cut into pieces.
