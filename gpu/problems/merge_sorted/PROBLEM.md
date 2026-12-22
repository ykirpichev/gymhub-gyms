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

<figure class="diagram"><svg viewBox="0 0 680 290" width="680" role="img" aria-label="Merge path: the merge as a path through a grid, cut by diagonals">
<rect x="130" y="18" width="48" height="26" rx="0" class="d-a"/>
<text x="154.0" y="35.0" class="d-text" text-anchor="middle">1</text>
<rect x="178" y="18" width="48" height="26" rx="0" class="d-a"/>
<text x="202.0" y="35.0" class="d-text" text-anchor="middle">3</text>
<rect x="226" y="18" width="48" height="26" rx="0" class="d-a"/>
<text x="250.0" y="35.0" class="d-text" text-anchor="middle">5</text>
<rect x="274" y="18" width="48" height="26" rx="0" class="d-a"/>
<text x="298.0" y="35.0" class="d-text" text-anchor="middle">8</text>
<rect x="86" y="50" width="34" height="48" rx="0" class="d-b"/>
<text x="103.0" y="78.0" class="d-text" text-anchor="middle">2</text>
<rect x="86" y="98" width="34" height="48" rx="0" class="d-b"/>
<text x="103.0" y="126.0" class="d-text" text-anchor="middle">3</text>
<rect x="86" y="146" width="34" height="48" rx="0" class="d-b"/>
<text x="103.0" y="174.0" class="d-text" text-anchor="middle">4</text>
<rect x="86" y="194" width="34" height="48" rx="0" class="d-b"/>
<text x="103.0" y="222.0" class="d-text" text-anchor="middle">9</text>
<text x="226" y="14" class="d-muted" text-anchor="middle">A: one step right for each value taken</text>
<text x="78" y="150" class="d-text" text-anchor="end">B</text>
<rect x="130" y="50" width="48" height="48" rx="0" class="d-fill"/>
<rect x="130" y="98" width="48" height="48" rx="0" class="d-fill"/>
<rect x="130" y="146" width="48" height="48" rx="0" class="d-fill"/>
<rect x="130" y="194" width="48" height="48" rx="0" class="d-fill"/>
<rect x="178" y="50" width="48" height="48" rx="0" class="d-fill"/>
<rect x="178" y="98" width="48" height="48" rx="0" class="d-fill"/>
<rect x="178" y="146" width="48" height="48" rx="0" class="d-fill"/>
<rect x="178" y="194" width="48" height="48" rx="0" class="d-fill"/>
<rect x="226" y="50" width="48" height="48" rx="0" class="d-fill"/>
<rect x="226" y="98" width="48" height="48" rx="0" class="d-fill"/>
<rect x="226" y="146" width="48" height="48" rx="0" class="d-fill"/>
<rect x="226" y="194" width="48" height="48" rx="0" class="d-fill"/>
<rect x="274" y="50" width="48" height="48" rx="0" class="d-fill"/>
<rect x="274" y="98" width="48" height="48" rx="0" class="d-fill"/>
<rect x="274" y="146" width="48" height="48" rx="0" class="d-fill"/>
<rect x="274" y="194" width="48" height="48" rx="0" class="d-fill"/>
<path d="M130,50 L178,50 L178,98 L226,98 L226,146 L226,194 L274,194 L322,194 L322,242" class="d-line" style="stroke-width:3"/>
<path d="M322,50 L130,242" class="d-line" stroke-dasharray="4 4"/>
<circle cx="226" cy="146" r="6" class="d-a"/>
<text x="400" y="66" class="d-text" text-anchor="start">The dashed diagonal is output 4:</text>
<text x="400" y="86" class="d-muted" text-anchor="start">every point on it has i + j = 4.</text>
<text x="400" y="112" class="d-text" text-anchor="start">The path crosses it at i = 2, j = 2.</text>
<text x="400" y="132" class="d-muted" text-anchor="start">So the first 4 outputs are 2 values of A</text>
<text x="400" y="150" class="d-muted" text-anchor="start">and 2 values of B. A binary search along</text>
<text x="400" y="168" class="d-muted" text-anchor="start">the diagonal finds this without merging.</text>
<rect x="400" y="196" width="32" height="26" rx="0" class="d-a"/>
<text x="416.0" y="213.0" class="d-text" text-anchor="middle">1</text>
<rect x="432" y="196" width="32" height="26" rx="0" class="d-b"/>
<text x="448.0" y="213.0" class="d-text" text-anchor="middle">2</text>
<rect x="464" y="196" width="32" height="26" rx="0" class="d-a"/>
<text x="480.0" y="213.0" class="d-text" text-anchor="middle">3</text>
<rect x="496" y="196" width="32" height="26" rx="0" class="d-b"/>
<text x="512.0" y="213.0" class="d-text" text-anchor="middle">3</text>
<rect x="528" y="196" width="32" height="26" rx="0" class="d-b"/>
<text x="544.0" y="213.0" class="d-text" text-anchor="middle">4</text>
<rect x="560" y="196" width="32" height="26" rx="0" class="d-a"/>
<text x="576.0" y="213.0" class="d-text" text-anchor="middle">5</text>
<rect x="592" y="196" width="32" height="26" rx="0" class="d-a"/>
<text x="608.0" y="213.0" class="d-text" text-anchor="middle">8</text>
<rect x="624" y="196" width="32" height="26" rx="0" class="d-b"/>
<text x="640.0" y="213.0" class="d-text" text-anchor="middle">9</text>
<path d="M528,190 L528,232" class="d-line"/>
<text x="464" y="244" class="d-muted" text-anchor="middle">thread 0</text>
<text x="592" y="244" class="d-muted" text-anchor="middle">thread 1</text>
</svg>
<figcaption>Merging [1, 3, 5, 8] with [2, 3, 4, 9]. Each thread searches the crossing point of its own diagonal and then merges its part alone.</figcaption></figure>

Give every thread a chunk of, say, 32 or 64 outputs. It finds the split for the start of its chunk, then runs the ordinary sequential merge for exactly that many outputs. Every thread does the same amount of work whatever the data looks like, reads two short contiguous runs, and writes one contiguous run of `C`.

Ranking does `N log N` work, and merge path does `N` work plus one search per chunk. Less work is not always less time, though. Neighbouring threads of the ranking version write close together, while neighbouring threads with 64 outputs each write far apart. Bench both, and think about how a whole block could share one chunk.

## Targets

`gpu-gym bench merge_sorted` prints your memory rate as a share of this GPU's copy peak, and the time of the PyTorch reference (a full sort of the concatenation).

| Tier | Target |
| ---- | ------ |
| Bronze | Correct on every case, including ties and one array entirely below the other |
| Silver | As fast as the PyTorch reference on the benchmark (2²⁴ + 2²⁴ elements) |
| Gold | At least 3 times faster than the PyTorch reference |

## In an interview

Merge path is a favourite because the whole idea fits on a whiteboard grid.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why does the diagonal search need only `O(log(min(NA, NB)))` steps?
- How does the tie rule make the result stable, and where would the wrong rule show up?
- How would you use this merge to build a full sort? To balance a CSR SpMV with a few huge rows?
