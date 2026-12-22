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

#### What it costs
8 bytes per element of compulsory traffic. Each thread writes 64 consecutive floats on its own, so a warp's store
touches 32 different places: the kernel is latency-bound, not bandwidth-bound, and lands well below the copy peak. Two
ways up: (1) a two-level scheme in which a block finds its range with one search, loads both runs into shared memory
(coalesced), merges there, and writes the block's output coalesced; (2) more loads in flight per thread by unrolling
the merge loop with conditional selects instead of branches.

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
