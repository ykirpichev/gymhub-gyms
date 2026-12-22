# Prefix sum

**Level:** medium   **Teaches:** scans inside a block, multi-block scans with block sums

**Course:** read [Parallel patterns](#/gym/cuda/patterns_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Write the running total of `A` to `B`: `B[i]` is the sum of everything in `A` up to and including `A[i]`. It is also called an inclusive scan.

It looks impossible to do in parallel, because every total needs the one before it. It is possible, and it is one of the most useful tricks on a GPU: scans hand out output positions in filtering, sorting and sparse kernels.

## Example

```
A = [3, 1, 4, 1, 5]
B = [3, 4, 8, 9, 14]

with blocks of 2 elements:       [3, 1]   [4, 1]   [5]
1. each block scans its part:    [3, 4]   [4, 5]   [5]
2. each block's total:            4        5        5
   total of the blocks before:    0        4        9
3. add that to every element:    [3, 4]   [8, 9]   [14]
```

## Arguments

| Name | Type           | Shape | Role   |
| ---- | -------------- | ----- | ------ |
| `A`  | `const float*` | `N`   | input  |
| `B`  | `float*`       | `N`   | output |
| `N`  | `int`          |       | size   |

## Formula

```
B[i] = A[0] + A[1] + ... + A[i]    for i = 0 .. N-1
```

The inputs are in `[-1, 1]`. Float32 rounding grows with `N`, so the check allows a small absolute error. Exclusive scans (where `B[i]` leaves out `A[i]`) fail.

## How to think about it

A loop is trivial on one thread: `B[i] = B[i-1] + A[i]`. But each step waits on the one before it, so it cannot use the rest of the GPU.

The trick is that addition is associative, so you can group the sums in any order. Inside one block, threads can build all running totals in about `log2(blockDim)` rounds. At round `d`, every element adds the value `2^d` places to its left. Blocks cannot see each other's shared memory, so a long array needs three steps:

1. Each block scans its own chunk and records the chunk's total.
2. Scan the list of chunk totals.
3. Each block adds the total of all chunks before it to its own values.

## In an interview

Scan is a favourite because it has a naive O(n log n) version and a work-efficient one, and it must work across blocks.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Explain the up-sweep and down-sweep, and why the work-efficient scan does O(n) additions.
- How do you scan an array larger than one block? (Scan blocks, scan the block sums, add back.)
- Name two algorithms built on scan. (Stream compaction, radix sort, top-p sampling.)
