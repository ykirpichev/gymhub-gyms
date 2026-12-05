# Lesson: irregular work on a regular machine

Map and reduce are easy on a GPU because every thread knows where its input and output live. The hard kernels are the
ones where **the position of an output depends on the data**: keep the elements that pass a filter, sort, merge, find
the largest k, build a sparse matrix. They all rest on the same foundation, the **prefix sum** (scan), and this track
follows it from a block of shared memory to arrays that are much larger than one block.

### A work-efficient scan

Hillis–Steele (in the parallel patterns track) finishes in `log₂ n` steps but does about `n log₂ n` additions. Blelloch's
scan does `2(n − 1)` and is the right choice once `n` is larger than a warp. It walks a balanced tree twice, in place:

```
input            3   1   7   0   4   1   6   3
up-sweep d=1     3   4   7   7   4   5   6   9      x[i] += x[i-1] for i = 1, 3, 5, 7
up-sweep d=2     3   4   7  11   4   5   6  14      x[i] += x[i-2] for i = 3, 7
up-sweep d=4     3   4   7  11   4   5   6  25      x[i] += x[i-4] for i = 7      (25 = total)
clear the root   3   4   7  11   4   5   6   0
down-sweep d=4   3   4   7   0   4   5   6  11      left child gets the parent, parent gets parent + old left
down-sweep d=2   3   0   7   4   4  11   6  16
down-sweep d=1   0   3   4  11  11  15  16  22      the exclusive scan
```

The up-sweep is a reduction that keeps its partial sums. The down-sweep pushes "the sum of everything to my left" from
the root to the leaves: at each node the left child inherits the parent's value and the right child gets the parent's
value plus the left subtree's sum, which the up-sweep left behind.

### Scanning an array larger than a block

The textbook answer has three kernels: scan each block and store its total; scan the totals (recursively); add each
block's offset back. It reads and writes the data twice and launches `log` levels of kernels.

Modern libraries scan in **a single pass** with *decoupled look-back* (Merrill and Garland, 2016). The array is cut
into tiles, one per block, and every tile owns a small descriptor in global memory with a status:

- `X`: nothing published yet.
- `A`: the tile's own **aggregate** (the sum of its elements) is published.
- `P`: the tile's inclusive **prefix** (the sum of everything up to and including the tile) is published.

Each block reduces its tile and publishes `A`. Then it *looks back* over its predecessors, newest first, adding
aggregates until it meets a tile in state `P`, whose prefix completes the sum. It publishes its own `P` and finally
scans its tile with the right offset. No tile waits for all of its predecessors: it only needs the nearest ones to
have published their aggregate, and the first `P` it meets cuts the walk short. In practice the look-back is a few
tiles long, and the whole scan reads the input once and writes the output once: **the cost of a memcpy**.

```mermaid
sequenceDiagram
  participant T2 as Tile 2
  participant T3 as Tile 3
  participant T4 as Tile 4
  T2->>T2: reduce, publish A(2)
  T3->>T3: reduce, publish A(3)
  T4->>T4: reduce, publish A(4)
  T2->>T2: look back, publish P(2)
  T4->>T3: read A(3), add it, keep walking
  T4->>T2: read P(2), add it, stop
  T4->>T4: publish P(4), scan the tile with that offset
```

The same machinery runs `cub::DeviceSelect` (compaction), `DevicePartition`, `ReduceByKey` and run-length encoding:
anything that is "a scan plus a scatter" becomes one pass.

### Compaction

To keep the elements that pass a test: compute a 0/1 flag per element, take the **exclusive scan** of the flags (each
kept element's output index), and scatter. The last index plus the last flag is the output size. Inside a warp the
scan is a ballot and a population count (previous track); across tiles it is the look-back above.

### Radix sort

The fastest GPU sorts for numeric keys are **least-significant-digit radix sorts**. With 8-bit digits a 32-bit key
needs four passes, and each pass is three steps you already know:

1. **Histogram** the current digit (256 bins, privatized per block).
2. **Exclusive scan** of the histogram: where each digit's bucket starts in the output.
3. **Scatter**: element with digit `d` goes to `offset[d]++`, preserving the input order inside each bucket.

Stability in step 3 is essential: pass `p` must not disturb the order that passes `0 … p − 1` established. On a GPU,
"preserving order" needs a rank for each element among the equal digits before it, which is again a scan, done per
tile with look-back for the offsets across tiles.

The scatter is the expensive step: 256 output streams means writes that do not coalesce, and every pass moves all the
data. Engineering goes into moving less: *Onesweep* computes the histograms of all digits in one read up front, so each
pass only reads and writes once; wider digits mean fewer passes but more buckets than L2 and the TLB like;
sorting **key–index pairs** and gathering the payload once at the end beats dragging a large payload through every
pass. Floats sort as integers after flipping the sign bit (and all bits of negative numbers).

### Merge path

Comparison sorts and set operations need a parallel **merge** of two sorted arrays `a` and `b`. Picture the merge as
a path through a grid, one step right for each element taken from `a` and one step down for each element taken from
`b`. The path crosses every anti-diagonal `i + j = d` exactly once, and the crossing point can be found by a **binary
search along the diagonal**, without merging anything. Pick `p` evenly spaced diagonals and you have `p` independent
merges of equal size, one per thread or block, however skewed the inputs are.

Merge path also balances **sparse matrix–vector products**: merging the row-end offsets with the list of non-zeros
gives every thread the same amount of *rows plus non-zeros*, so one enormous row cannot starve the others.

### Selecting instead of sorting

Top-k for sampling or beam search needs the k largest values, not a sorted array. **Radix select** histograms the most
significant digit, finds the bucket that contains the k-th largest element, and recurses into that bucket only: after
the first pass almost all elements are out of the game. For small k (say up to 32 or 64), each warp can also keep its
candidates sorted in registers with a bitonic network and merge them across warps.

### What the libraries give you

| Need | CUB / Thrust |
|---|---|
| Prefix sum | `cub::DeviceScan::InclusiveSum`, `ExclusiveSum`; `thrust::inclusive_scan` |
| Keep by predicate or flags | `cub::DeviceSelect::If`, `Flagged`; `thrust::copy_if` |
| Sort numeric keys (and values) | `cub::DeviceRadixSort::SortKeys`, `SortPairs`; `thrust::sort` |
| Sort with a comparator | `cub::DeviceMergeSort`; `thrust::sort` with a functor |
| Sum by key, run lengths | `cub::DeviceReduce::ReduceByKey`, `cub::DeviceRunLengthEncode` |
| Histogram | `cub::DeviceHistogram::HistogramEven` |

Write these by hand to learn them, and to fuse them into a larger kernel. Otherwise call them: they are tuned per
architecture and hard to beat.

### Where to go next
- **In the lab:** the CUDA kernels lab has a track beside this one, "Deep dive: scan, sort and select at scale": [Top-k per row](#/gym/gpu/top_k), [Sort](#/gym/gpu/sort), [Merge two sorted arrays](#/gym/gpu/merge_sorted), [Sort key-value pairs](#/gym/gpu/sort_pairs).
- CUDA kernels lab: [prefix sum](#/gym/gpu/prefix_sum), [histogram](#/gym/gpu/histogram), [sort](#/gym/gpu/sort),
  [top-k](#/gym/gpu/top_k) and [SpMV](#/gym/gpu/spmv_csr).
- *Single-pass Parallel Prefix Scan with Decoupled Look-back* (Merrill, Garland) and *GPU Merge Path* (Green, McColl,
  Bader) are short and readable.
