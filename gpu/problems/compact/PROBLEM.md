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

```
X      3  -1   0  2.5  -7   4
flag   1   0   0   1    0   1
scan   0   1   1   1    2   2      exclusive prefix sum of flag = output index of each kept element
```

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
