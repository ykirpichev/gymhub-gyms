# Merge two sorted arrays

**Level:** hard   **Teaches:** merge path, binary search per thread, load balancing for data-dependent work

**Course:** read [Deep dive: scan, sort and select at scale](#/gym/cuda/scale_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

You have two lists that are already sorted. Combine them into one sorted list, like two sorted piles of cards.

By hand you would compare the two top cards again and again and take the smaller one. That is one long chain of decisions, and a GPU needs thousands of independent ones. So each thread has to find out *where in the two piles its own part of the result begins*, without merging everything before it.

Merge sort repeats this step, and set operations (union, intersection) and balanced sparse kernels are built on it.

## Example

```
A = [1, 3, 5, 7]
B = [2, 2.5, 6]
C = [1, 2, 2.5, 3, 5, 6, 7]

three threads, each writes 3 values of C:
thread 0 starts at C[0]: 0 taken from A, 0 from B, writes 1, 2, 2.5
thread 1 starts at C[3]: 1 taken from A, 2 from B, writes 3, 5, 6
thread 2 starts at C[6]: 3 taken from A, 3 from B, writes 7
```

Once a thread knows its two starting points, it merges its few values in the ordinary way.

## Arguments

| Name | Type           | Shape     | Role   |
| ---- | -------------- | --------- | ------ |
| `A`  | `const float*` | `NA`      | input  |
| `B`  | `const float*` | `NB`      | input  |
| `C`  | `float*`       | `NA + NB` | output |
| `NA` | `int`          |           | size   |
| `NB` | `int`          |           | size   |

Both inputs have at least one element; together they have up to about 33 million. Values can repeat, inside one array and between the two. There are no `NaN`s.

## Formula

```
C = sorted(A followed by B)
```

## How to think about it

The sequential merge walks two cursors and is inherently serial: where you are in `A` depends on everything merged so far. Two parallel ideas:

**Rank every element.** The position of `A[i]` in `C` is `i` plus the number of elements of `B` that come before it, which a binary search in `B` finds. One thread per element, `log₂` steps each, a scattered write. It is easy and correct if you break ties consistently: an element of `A` goes before equal elements of `B` (count the elements of `B` that are *strictly smaller*), and an element of `B` goes after equal elements of `A` (count the elements of `A` that are *smaller or equal*). With the same rule on both sides, two equal values would claim the same slot.

**Merge path.** Think of the merge as a path on a grid: one step right for each element taken from `A`, one step down for each from `B`. The first `d` elements of `C` consist of the first `i` of `A` and the first `d − i` of `B`, for exactly one `i`, and a **binary search along the diagonal** `i + j = d` finds it without merging anything:

```
lo = max(0, d - NB), hi = min(d, NA)
while lo < hi:
    mid = (lo + hi) / 2
    if A[mid] <= B[d - mid - 1]: lo = mid + 1      # A[mid] belongs to the first d
    else:                        hi = mid
i = lo, j = d - lo
```

Give every thread a chunk of, say, 32 or 64 outputs. It finds the split for the start of its chunk, then runs the ordinary sequential merge for exactly that many outputs. Every thread does the same amount of work whatever the data looks like, reads two short contiguous runs, and writes one contiguous run of `C`.

The ranking version does `N log N` work and scatters its writes; merge path does `N` work plus one search per chunk and writes sequentially. On the benchmark the difference is large.

## Targets

`gpu-gym bench merge_sorted` prints your memory rate as a share of this GPU's copy peak, and the time of the PyTorch reference (a full sort of the concatenation).

| Tier | Target |
| ---- | ------ |
| Bronze | Correct on every case, including ties and one array entirely below the other |
| Silver | As fast as the PyTorch reference on the benchmark (2²⁴ + 2²⁴ elements) |
| Gold | At least 2 times faster than the PyTorch reference |

## In an interview

Merge path is a favourite because the whole idea fits on a whiteboard grid.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why does the diagonal search need only `O(log(min(NA, NB)))` steps?
- How does the tie rule make the result stable, and where would the wrong rule show up?
- How would you use this merge to build a full sort? To balance a CSR SpMV with a few huge rows?
