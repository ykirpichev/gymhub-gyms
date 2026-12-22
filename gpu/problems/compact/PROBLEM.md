# Stream compaction

**Level:** hard   **Teaches:** scan as an index generator, ballot and popcount inside a warp, offsets across blocks

**Course:** read [Parallel patterns](#/gym/cuda/patterns_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Filter an array. Keep the elements of `X` that are greater than zero, pack them together at the front of `Y` **in their original order**, and write how many there are to `count[0]`. Fill the rest of `Y` with zeros. In PyTorch this is `X[X > 0]`.

Deciding what to keep is easy. The hard part is knowing *where to put it*: the place of an element depends on how many elements before it were kept, and those belong to other threads. The same problem appears when you drop masked tokens, filter candidates or build a sparse matrix.

## Example

```
X     = [3, -1, 0, 2.5, -7, 4]
Y     = [3, 2.5, 4, 0, 0, 0]
count = [3]

two blocks of 3 elements:     [3, -1, 0]     [2.5, -7, 4]
how many does it keep?         1              2
where does it start?           0              1
so it writes:                  Y[0] = 3       Y[1] = 2.5, Y[2] = 4
```

## Arguments

| Name    | Type           | Shape | Role   |
| ------- | -------------- | ----- | ------ |
| `X`     | `const float*` | `N`   | input  |
| `Y`     | `float*`       | `N`   | output |
| `count` | `int*`         | `1`   | output |
| `N`     | `int`          |       | size   |

`N` is any size up to about 33 million. There are no `NaN`s. Every element of `Y` must be written.

## Formula

```
kept     = [X[i] for i in 0..N-1 if X[i] > 0]         in input order
Y[j]     = kept[j] for j < len(kept), else 0
count[0] = len(kept)
```

## How to think about it

A map kernel knows where each output goes. Here the position of an output depends on **how many earlier elements were kept**, which no thread knows on its own. That number is an *exclusive prefix sum* of the 0/1 keep flags:

<figure class="diagram"><svg viewBox="0 0 680 232" width="680" role="img" aria-label="Compaction: flags, exclusive scan, scatter">
<text x="108" y="35" class="d-text" text-anchor="end">X</text>
<text x="108" y="87" class="d-text" text-anchor="end">keep?</text>
<text x="108" y="139" class="d-text" text-anchor="end">scan</text>
<text x="108" y="217" class="d-text" text-anchor="end">Y</text>
<rect x="120" y="18" width="56" height="26" rx="0" class="d-a"/>
<text x="148.0" y="35.0" class="d-text" text-anchor="middle">3</text>
<rect x="120" y="70" width="56" height="26" rx="0" class="d-a"/>
<text x="148.0" y="87.0" class="d-text" text-anchor="middle">1</text>
<rect x="120" y="122" width="56" height="26" rx="0" class="d-a"/>
<text x="148.0" y="139.0" class="d-text" text-anchor="middle">0</text>
<path d="M148,150 L148,196" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="176" y="18" width="56" height="26" rx="0" class="d-fill"/>
<text x="204.0" y="35.0" class="d-text" text-anchor="middle">-1</text>
<rect x="176" y="70" width="56" height="26" rx="0" class="d-fill"/>
<text x="204.0" y="87.0" class="d-text" text-anchor="middle">0</text>
<rect x="176" y="122" width="56" height="26" rx="0" class="d-fill"/>
<text x="204.0" y="139.0" class="d-muted" text-anchor="middle">1</text>
<rect x="232" y="18" width="56" height="26" rx="0" class="d-fill"/>
<text x="260.0" y="35.0" class="d-text" text-anchor="middle">0</text>
<rect x="232" y="70" width="56" height="26" rx="0" class="d-fill"/>
<text x="260.0" y="87.0" class="d-text" text-anchor="middle">0</text>
<rect x="232" y="122" width="56" height="26" rx="0" class="d-fill"/>
<text x="260.0" y="139.0" class="d-muted" text-anchor="middle">1</text>
<rect x="288" y="18" width="56" height="26" rx="0" class="d-a"/>
<text x="316.0" y="35.0" class="d-text" text-anchor="middle">2.5</text>
<rect x="288" y="70" width="56" height="26" rx="0" class="d-a"/>
<text x="316.0" y="87.0" class="d-text" text-anchor="middle">1</text>
<rect x="288" y="122" width="56" height="26" rx="0" class="d-a"/>
<text x="316.0" y="139.0" class="d-text" text-anchor="middle">1</text>
<path d="M316,150 L204,196" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="344" y="18" width="56" height="26" rx="0" class="d-fill"/>
<text x="372.0" y="35.0" class="d-text" text-anchor="middle">-7</text>
<rect x="344" y="70" width="56" height="26" rx="0" class="d-fill"/>
<text x="372.0" y="87.0" class="d-text" text-anchor="middle">0</text>
<rect x="344" y="122" width="56" height="26" rx="0" class="d-fill"/>
<text x="372.0" y="139.0" class="d-muted" text-anchor="middle">2</text>
<rect x="400" y="18" width="56" height="26" rx="0" class="d-a"/>
<text x="428.0" y="35.0" class="d-text" text-anchor="middle">4</text>
<rect x="400" y="70" width="56" height="26" rx="0" class="d-a"/>
<text x="428.0" y="87.0" class="d-text" text-anchor="middle">1</text>
<rect x="400" y="122" width="56" height="26" rx="0" class="d-a"/>
<text x="428.0" y="139.0" class="d-text" text-anchor="middle">2</text>
<path d="M428,150 L260,196" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="456" y="18" width="56" height="26" rx="0" class="d-fill"/>
<text x="484.0" y="35.0" class="d-text" text-anchor="middle">-2</text>
<rect x="456" y="70" width="56" height="26" rx="0" class="d-fill"/>
<text x="484.0" y="87.0" class="d-text" text-anchor="middle">0</text>
<rect x="456" y="122" width="56" height="26" rx="0" class="d-fill"/>
<text x="484.0" y="139.0" class="d-muted" text-anchor="middle">3</text>
<rect x="512" y="18" width="56" height="26" rx="0" class="d-a"/>
<text x="540.0" y="35.0" class="d-text" text-anchor="middle">8</text>
<rect x="512" y="70" width="56" height="26" rx="0" class="d-a"/>
<text x="540.0" y="87.0" class="d-text" text-anchor="middle">1</text>
<rect x="512" y="122" width="56" height="26" rx="0" class="d-a"/>
<text x="540.0" y="139.0" class="d-text" text-anchor="middle">3</text>
<path d="M540,150 L316,196" class="d-line" marker-end="url(#d-arrow)"/>
<rect x="120" y="200" width="56" height="26" rx="0" class="d-a"/>
<text x="148.0" y="217.0" class="d-text" text-anchor="middle">3</text>
<rect x="176" y="200" width="56" height="26" rx="0" class="d-a"/>
<text x="204.0" y="217.0" class="d-text" text-anchor="middle">2.5</text>
<rect x="232" y="200" width="56" height="26" rx="0" class="d-a"/>
<text x="260.0" y="217.0" class="d-text" text-anchor="middle">4</text>
<rect x="288" y="200" width="56" height="26" rx="0" class="d-a"/>
<text x="316.0" y="217.0" class="d-text" text-anchor="middle">8</text>
<rect x="344" y="200" width="56" height="26" rx="0" class="d-box"/>
<text x="372.0" y="217.0" class="d-muted" text-anchor="middle">0</text>
<rect x="400" y="200" width="56" height="26" rx="0" class="d-box"/>
<text x="428.0" y="217.0" class="d-muted" text-anchor="middle">0</text>
<rect x="456" y="200" width="56" height="26" rx="0" class="d-box"/>
<text x="484.0" y="217.0" class="d-muted" text-anchor="middle">0</text>
<rect x="512" y="200" width="56" height="26" rx="0" class="d-box"/>
<text x="540.0" y="217.0" class="d-muted" text-anchor="middle">0</text>
</svg>
<figcaption>The scan counts the kept values before each position. For a kept value, that count is its place in Y. The rest of Y is filled with 0, and count is 4.</figcaption></figure>

So compaction is: flags, scan, scatter. The interesting part is doing the scan cheaply at three scales.

- **Inside a warp** there is no need for a scan at all. `__ballot_sync` gives all 32 flags in one register, and `__popc(mask & ((1u << lane) - 1))` counts the kept lanes below this one.
- **Inside a block**, each warp needs the number of kept elements in the warps before it: a tiny scan over at most 32 per-warp counts in shared memory.
- **Across blocks**, each block needs the total of all blocks before it. The simple way uses three kernels: (1) every block counts its kept elements into `block_counts[b]`; (2) an exclusive scan turns the counts into `block_offsets[b]` (you wrote this kernel in `prefix_sum`); (3) every block recomputes its flags and scatters with its offset.

The three-kernel version reads `X` twice. A single-pass version exists (each block publishes its count and looks back at its predecessors), and it is what `cub::DeviceSelect` does; try it after the simple version passes.

One shortcut does **not** work here: claiming output space with `atomicAdd(&cursor, n)`. It is fast and keeps the right elements, but blocks finish in an unpredictable order, so the output order is not the input order.

## Targets

`gpu-gym bench compact` prints your memory rate as a share of this GPU's copy peak and the time of the PyTorch reference (`X[X > 0]`).

| Tier | Target |
| ---- | ------ |
| Bronze | Correct on every case, including "nothing kept" and "everything kept" |
| Silver | At most 1.5 times the time of the PyTorch reference on the benchmark (33.5 million elements, half kept) |
| Gold | As fast as the PyTorch reference, or faster |

## In an interview

Compaction is the standard example of "a scan turns a data-dependent problem into a map".

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why does an exclusive scan of the flags give the output index?
- What does the `atomicAdd` version give up, and when is that acceptable?
- How would you compact key–value pairs, or keep by a mask that is already computed?
