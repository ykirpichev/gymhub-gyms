# Find the bugs: dot product

**Level:** medium   **Teaches:** races, barriers, uninitialized memory, testing a fix

**Course:** read [Performance and profiling](#/gym/cuda/performance_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

A colleague wrote a kernel for the dot product of `A` and `B`. It compiles, it follows a sensible design, and it gives wrong answers. The starter is their code, and it has **four bugs**. Find and fix all of them, and keep the design: a grid-stride loop, a warp reduction, a block reduction, one update of `out` per block.

A file that is identical to the starter counts as "not started", so make your first fix before you run the tests.

## Example

```
A = [1, 2, 3]
B = [4, 5, 6]
out = [32]
```

## Arguments

| Name  | Type           | Shape | Role   |
| ----- | -------------- | ----- | ------ |
| `A`   | `const float*` | `N`   | input  |
| `B`   | `const float*` | `N`   | input  |
| `out` | `float*`       | `1`   | output |
| `N`   | `int`          |       | size   |

## Formula

```
out[0] = sum over i in [0, N) of A[i] * B[i]
```

The check allows `atol = 1e-3` and `rtol = 1e-5`, so any order of additions passes.

## How to think about it

Read before you run. Follow one value from its load to `out[0]`, and at every step ask three questions:

1. **Has this memory been written?** Neither shared memory nor `out` starts at zero.
2. **Has it been written *yet*?** Threads of different warps do not run in step. Only a barrier tells you that another warp is done.
3. **Can someone else be writing it now?** If two threads may update one address, the update must be atomic.

Then use the tests as evidence. The small cases use one block of 256 threads, the larger ones use several, so *which* cases fail tells you whether a bug is inside a block or between blocks. A race can also pass by luck: do not remove a fix because the tests pass without it.

## In an interview

"This kernel is sometimes wrong. Find out why" is a common question, and reading code for races is what it tests.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Two runs of a kernel give different answers. What do you check, in what order?
- Which of these four bugs could a test suite miss, and how would you make them show up?
- Which tools find such bugs, and which ones can they not find?
