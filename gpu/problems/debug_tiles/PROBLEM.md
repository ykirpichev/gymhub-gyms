# Find the bugs: tiled matmul

**Level:** medium   **Teaches:** partial tiles, strides, barriers in a loop, choosing test shapes

**Course:** read [Performance and profiling](#/gym/cuda/performance_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

A colleague wrote the tiled matrix multiply from `matmul`. They tested it on one size, 32 × 32, and it was right. On other sizes it is wrong. The starter is their code, and it has **four bugs**. Find and fix all of them, and keep the design: a block computes a 32 × 32 tile of `C` and brings one tile of `A` and one of `B` at a time into shared memory.

A file that is identical to the starter counts as "not started", so make your first fix before you run the tests.

## Example

```
A = [[1, 2],     B = [[5, 6],     C = [[19, 22],
     [3, 4]]          [7, 8]]          [43, 50]]
```

The tests use these shapes, in this order. Most differ from 32 × 32 in one way only, and that is a clue:

| Test (`A` @ `B`) | What is new |
| ---------------- | ----------- |
| `2x2 @ 2x2` | everything is smaller than one tile |
| `32x32 @ 32x32` | exactly one tile |
| `64x64 @ 64x64` | several blocks, and two steps along `K` |
| `32x80 @ 80x32` | `K` is not `N`, and the last step along `K` is not full |
| `64x32 @ 32x96` | not square |
| `33x32 @ 32x32` | one extra row |
| `17x13 @ 13x19` | no size is a multiple of anything |
| `200x129 @ 129x333` | all of it together |

## Arguments

| Name | Type           | Shape   | Role   |
| ---- | -------------- | ------- | ------ |
| `A`  | `const float*` | `M × K` | input  |
| `B`  | `const float*` | `K × N` | input  |
| `C`  | `float*`       | `M × N` | output |
| `M`  | `int`          |         | size   |
| `N`  | `int`          |         | size   |
| `K`  | `int`          |         | size   |

All matrices are row-major. `M`, `N` and `K` can be any size, not only multiples of 32.

## Formula

```
C[m, n] = sum over k of A[m, k] * B[k, n]
```

## How to think about it

For each shape in the table, ask three questions of the code:

1. **Is there a block for every output?** Count the blocks for 33 rows.
2. **What is in every cell of the shared tiles when the sum reads them?** Follow a cell that lies outside the matrix. Then follow it again in the second step along `K`.
3. **Who may still be reading a tile when the next one is written?** Threads of different warps do not run in step.

An index bug can hide when two sizes are equal. For each `row * something`, say out loud which matrix it is and how long its rows are.

## In an interview

Most people can write the main loop of a tiled kernel. The borders are where the candidates differ, and "which sizes would you test?" is the natural next question.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Pick the smallest set of shapes that would have caught all four bugs.
- The padding cells must hold 0. Is it enough to write 0 into only one of the two tiles?
- Where could you put a barrier so that this kernel hangs, and what would you see?
