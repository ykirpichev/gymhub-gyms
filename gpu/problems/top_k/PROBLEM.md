# Top-k per row

**Level:** hard   **Teaches:** selection without a full sort, per-thread heaps, warp-level merging, radix select

**Course:** read [Deep dive: scan, sort and select at scale](#/gym/cuda/scale_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Find the `k` largest numbers of every row, and write them in order, largest first. A language model does this before it picks the next word: it keeps only the `k` best candidates out of a vocabulary of about 50,000.

You need the values only, not their positions. This is `torch.topk(X, k, dim=-1).values`. Sorting the whole row would work, but it orders 50,000 numbers to use 50 of them.

## Example

```
X = [[3, 1, 4, 1, 5],      k = 2
     [9, 2, 6, 5, 3]]

Y = [[5, 4],
     [9, 6]]

row 0, split between two threads:
thread 0 reads 3, 1, 4  and keeps its best two:   [4, 3]
thread 1 reads 1, 5     and keeps its best two:   [5, 1]
merge the two lists, keep the best two:           [5, 4]
```

## Arguments

| Name   | Type           | Shape         | Role   |
| ------ | -------------- | ------------- | ------ |
| `X`    | `const float*` | `rows × cols` | input  |
| `Y`    | `float*`       | `rows × k`    | output |
| `rows` | `int`          |               | size   |
| `cols` | `int`          |               | size   |
| `k`    | `int`          |               | size   |

`1 <= k <= cols` and `k <= 64`. Rows are long, up to about 50,000 columns (a vocabulary). Values can repeat; a repeated value appears in `Y` as many times as it is among the top `k`. The comparison is exact.

## Formula

```
Y[r, :] = the k largest entries of X[r, :], in decreasing order
```

## How to think about it

Sorting each row and taking the first `k` is correct, but it does far more work than needed: a 32,768-long row needs only 50 values. Selection keeps a small candidate set instead.

One way: give each row a block. Each thread scans its share of the row and keeps its own top `k` in registers or shared memory, a sorted list where a new value that beats the smallest one is inserted. Then merge the threads' lists, pairwise in a tree, until one list of `k` remains. The scan reads the row once, which is all the memory traffic there is, and the merge is small.

A variant uses one set of candidates for the whole block. All threads compare their next value with a shared limit, the smallest value that is still in the top `k`. Only the few values above the limit are added to the set. When the set is full, sort it, keep the best `k`, and raise the limit.

<figure class="diagram"><svg viewBox="0 0 680 232" width="680" role="img" aria-label="Top k with a limit: most values are rejected with one comparison">
<text x="20" y="20" class="d-text" text-anchor="start">k = 2. The block has seen 4, 9, 2 and 7 and kept the best two:</text>
<rect x="20" y="34" width="44" height="28" rx="0" class="d-a"/>
<text x="42.0" y="52.0" class="d-text" text-anchor="middle">9</text>
<rect x="64" y="34" width="44" height="28" rx="0" class="d-a"/>
<text x="86.0" y="52.0" class="d-text" text-anchor="middle">7</text>
<text x="122" y="53" class="d-muted" text-anchor="start">limit = 7, the smallest value that is still in</text>
<text x="20" y="96" class="d-text" text-anchor="start">The next eight values, one per thread:</text>
<rect x="20" y="108" width="52" height="28" rx="0" class="d-fill"/>
<text x="46.0" y="126.0" class="d-muted" text-anchor="middle">3</text>
<text x="46" y="154" class="d-muted" text-anchor="middle">no</text>
<rect x="72" y="108" width="52" height="28" rx="0" class="d-fill"/>
<text x="98.0" y="126.0" class="d-muted" text-anchor="middle">6</text>
<text x="98" y="154" class="d-muted" text-anchor="middle">no</text>
<rect x="124" y="108" width="52" height="28" rx="0" class="d-b"/>
<text x="150.0" y="126.0" class="d-text" text-anchor="middle">8</text>
<text x="150" y="154" class="d-text" text-anchor="middle">keep</text>
<rect x="176" y="108" width="52" height="28" rx="0" class="d-fill"/>
<text x="202.0" y="126.0" class="d-muted" text-anchor="middle">1</text>
<text x="202" y="154" class="d-muted" text-anchor="middle">no</text>
<rect x="228" y="108" width="52" height="28" rx="0" class="d-fill"/>
<text x="254.0" y="126.0" class="d-muted" text-anchor="middle">5</text>
<text x="254" y="154" class="d-muted" text-anchor="middle">no</text>
<rect x="280" y="108" width="52" height="28" rx="0" class="d-fill"/>
<text x="306.0" y="126.0" class="d-muted" text-anchor="middle">2</text>
<text x="306" y="154" class="d-muted" text-anchor="middle">no</text>
<rect x="332" y="108" width="52" height="28" rx="0" class="d-fill"/>
<text x="358.0" y="126.0" class="d-muted" text-anchor="middle">7</text>
<text x="358" y="154" class="d-muted" text-anchor="middle">no</text>
<rect x="384" y="108" width="52" height="28" rx="0" class="d-fill"/>
<text x="410.0" y="126.0" class="d-muted" text-anchor="middle">4</text>
<text x="410" y="154" class="d-muted" text-anchor="middle">no</text>
<path d="M150,162 L150,186" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="20" y="192" width="44" height="28" rx="0" class="d-a"/>
<text x="42.0" y="210.0" class="d-text" text-anchor="middle">9</text>
<rect x="64" y="192" width="44" height="28" rx="0" class="d-a"/>
<text x="86.0" y="210.0" class="d-text" text-anchor="middle">7</text>
<rect x="124" y="192" width="44" height="28" rx="0" class="d-b"/>
<text x="146.0" y="210.0" class="d-text" text-anchor="middle">8</text>
<text x="184" y="211" class="d-muted" text-anchor="start">Candidates. Sorted when the room runs out: 9, 8, and the limit is now 8.</text>
</svg>
<figcaption>Seven of eight values stop at one comparison, and the limit only rises. The longer the row, the fewer values get past it.</figcaption></figure>

Another way is radix select: look at the bits of the values from the top, count how many values fall in each bucket with a histogram, and narrow down to the bucket that holds the `k`-th largest value. Then collect everything above it. Floats can be compared as integers after flipping their bits so that the order is preserved: `u = bits ^ ((bits >> 31) ? 0xFFFFFFFF : 0x80000000)`.

## In an interview

Selection on a GPU: sorting everything is wasteful when k is small.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- What would you do for k = 1, for k = 50 of a 150K vocabulary, and for k = n / 2?
- How does top-p sampling relate, and why does it need a sort or a scan?
- How do you break ties deterministically?
