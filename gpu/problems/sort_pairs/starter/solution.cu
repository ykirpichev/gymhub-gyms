#include <cuda_runtime.h>

// Sort the pairs (keys[i], values[i]) by key, ascending and stable, into keys_out and values_out.
__global__ void scatter_kernel(const int* keys, const int* values, int* keys_dst, int* values_dst,
                               const int* start, int N, int shift) {
    // Your code:
    // One scatter pass of a radix sort: move every pair to its place for one digit of
    // the key.
    // 1. Read the pair and extract the current digit: some bits of the key, at position
    //    shift.
    // 2. Its place = the start for this digit and this block + how many equal digits
    //    come before it in the block.
    // 3. Write the key and its value there.
}

extern "C" void solve(const int* keys, const int* values, int* keys_out, int* values_out, int N) {
    // Your code:
    // 1. Allocate a second pair of buffers and the count tables (cudaMalloc).
    // 2. For each digit, lowest first: count the digits per block, scan the counts into
    //    starting positions, scatter.
    // 3. Make sure the result of the last pass ends up in keys_out and values_out.
    //    Synchronize and free.
}
