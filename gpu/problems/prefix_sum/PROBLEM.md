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

1. Each block computes the total of its own chunk.
2. Scan the list of chunk totals. This gives each chunk its start: the total of all chunks before it.
3. Each block computes the running totals of its chunk, beginning at its start.

<figure class="diagram"><svg viewBox="0 0 680 262" width="680" role="img" aria-label="A scan in three passes: chunk sums, a scan of the sums, a scan inside each chunk">
<text x="108" y="35" class="d-text" text-anchor="end">A</text>
<rect x="120" y="18" width="40" height="26" rx="0" class="d-a"/>
<text x="140.0" y="35.0" class="d-text" text-anchor="middle">3</text>
<rect x="160" y="18" width="40" height="26" rx="0" class="d-a"/>
<text x="180.0" y="35.0" class="d-text" text-anchor="middle">1</text>
<rect x="200" y="18" width="40" height="26" rx="0" class="d-a"/>
<text x="220.0" y="35.0" class="d-text" text-anchor="middle">4</text>
<rect x="240" y="18" width="40" height="26" rx="0" class="d-a"/>
<text x="260.0" y="35.0" class="d-text" text-anchor="middle">1</text>
<rect x="294" y="18" width="40" height="26" rx="0" class="d-b"/>
<text x="314.0" y="35.0" class="d-text" text-anchor="middle">5</text>
<rect x="334" y="18" width="40" height="26" rx="0" class="d-b"/>
<text x="354.0" y="35.0" class="d-text" text-anchor="middle">9</text>
<rect x="374" y="18" width="40" height="26" rx="0" class="d-b"/>
<text x="394.0" y="35.0" class="d-text" text-anchor="middle">2</text>
<rect x="414" y="18" width="40" height="26" rx="0" class="d-b"/>
<text x="434.0" y="35.0" class="d-text" text-anchor="middle">6</text>
<rect x="468" y="18" width="40" height="26" rx="0" class="d-box"/>
<text x="488.0" y="35.0" class="d-text" text-anchor="middle">5</text>
<rect x="508" y="18" width="40" height="26" rx="0" class="d-box"/>
<text x="528.0" y="35.0" class="d-text" text-anchor="middle">3</text>
<rect x="548" y="18" width="40" height="26" rx="0" class="d-box"/>
<text x="568.0" y="35.0" class="d-text" text-anchor="middle">5</text>
<rect x="588" y="18" width="40" height="26" rx="0" class="d-box"/>
<text x="608.0" y="35.0" class="d-text" text-anchor="middle">8</text>
<text x="108" y="103" class="d-text" text-anchor="end">1. sums</text>
<text x="108" y="161" class="d-text" text-anchor="end">2. starts</text>
<text x="108" y="237" class="d-text" text-anchor="end">3. B</text>
<path d="M200,46 L200,82" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="170" y="86" width="60" height="26" rx="0" class="d-a"/>
<text x="200.0" y="103.0" class="d-text" text-anchor="middle">9</text>
<rect x="170" y="144" width="60" height="26" rx="0" class="d-a"/>
<text x="200.0" y="161.0" class="d-text" text-anchor="middle">0</text>
<path d="M232,101 L340,150" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M200,172 L200,214" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M374,46 L374,82" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="344" y="86" width="60" height="26" rx="0" class="d-b"/>
<text x="374.0" y="103.0" class="d-text" text-anchor="middle">22</text>
<rect x="344" y="144" width="60" height="26" rx="0" class="d-b"/>
<text x="374.0" y="161.0" class="d-text" text-anchor="middle">9</text>
<path d="M406,101 L514,150" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M374,172 L374,214" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M548,46 L548,82" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="518" y="86" width="60" height="26" rx="0" class="d-box"/>
<text x="548.0" y="103.0" class="d-text" text-anchor="middle">21</text>
<rect x="518" y="144" width="60" height="26" rx="0" class="d-box"/>
<text x="548.0" y="161.0" class="d-text" text-anchor="middle">31</text>
<path d="M548,172 L548,214" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="120" y="220" width="40" height="26" rx="0" class="d-a"/>
<text x="140.0" y="237.0" class="d-text" text-anchor="middle">3</text>
<rect x="160" y="220" width="40" height="26" rx="0" class="d-a"/>
<text x="180.0" y="237.0" class="d-text" text-anchor="middle">4</text>
<rect x="200" y="220" width="40" height="26" rx="0" class="d-a"/>
<text x="220.0" y="237.0" class="d-text" text-anchor="middle">8</text>
<rect x="240" y="220" width="40" height="26" rx="0" class="d-a"/>
<text x="260.0" y="237.0" class="d-text" text-anchor="middle">9</text>
<rect x="294" y="220" width="40" height="26" rx="0" class="d-b"/>
<text x="314.0" y="237.0" class="d-text" text-anchor="middle">14</text>
<rect x="334" y="220" width="40" height="26" rx="0" class="d-b"/>
<text x="354.0" y="237.0" class="d-text" text-anchor="middle">23</text>
<rect x="374" y="220" width="40" height="26" rx="0" class="d-b"/>
<text x="394.0" y="237.0" class="d-text" text-anchor="middle">25</text>
<rect x="414" y="220" width="40" height="26" rx="0" class="d-b"/>
<text x="434.0" y="237.0" class="d-text" text-anchor="middle">31</text>
<rect x="468" y="220" width="40" height="26" rx="0" class="d-box"/>
<text x="488.0" y="237.0" class="d-text" text-anchor="middle">36</text>
<rect x="508" y="220" width="40" height="26" rx="0" class="d-box"/>
<text x="528.0" y="237.0" class="d-text" text-anchor="middle">39</text>
<rect x="548" y="220" width="40" height="26" rx="0" class="d-box"/>
<text x="568.0" y="237.0" class="d-text" text-anchor="middle">44</text>
<rect x="588" y="220" width="40" height="26" rx="0" class="d-box"/>
<text x="608.0" y="237.0" class="d-text" text-anchor="middle">52</text>
<text x="384" y="196" class="d-muted" text-anchor="start">start + running sum</text>
</svg>
<figcaption>Three blocks with four values each. A start is the sum of all chunks before this one, so block 1 begins at 9 and block 2 at 31. After that, no block needs to know anything about the others.</figcaption></figure>

You can also scan each chunk already in step 1, and only add the start in step 3. Both are correct. Compare how often each version reads and writes the whole array.

## In an interview

Scan is a favourite because it has a naive O(n log n) version and a work-efficient one, and it must work across blocks.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Explain the up-sweep and down-sweep, and why the work-efficient scan does O(n) additions.
- How do you scan an array larger than one block? (Scan blocks, scan the block sums, add back.)
- Name two algorithms built on scan. (Stream compaction, radix sort, top-p sampling.)
