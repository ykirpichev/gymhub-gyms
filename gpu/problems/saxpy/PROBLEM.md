# SAXPY

**Level:** easy   **Teaches:** scalar arguments, fusing operations into one pass

**Course:** read [Your first kernels](#/gym/cuda/model_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Multiply every element of `A` by the same number `alpha`, add the matching element of `B`, and write the result to `C`. The name comes from the BLAS library: **S**ingle-precision **A** times **X** **P**lus **Y**. A weight update in training has this shape: new weights = weights − learning rate × gradient.

Do both operations in one kernel. Do not write `alpha * A` to memory first and add `B` later.

## Example

```
alpha = 2
A = [1, 2]
B = [3, 4]

C[0] = 2*1 + 3 = 5
C[1] = 2*2 + 4 = 8
C = [5, 8]
```

## Arguments

| Name    | Type           | Shape | Role   |
| ------- | -------------- | ----- | ------ |
| `A`     | `const float*` | `N`   | input  |
| `B`     | `const float*` | `N`   | input  |
| `C`     | `float*`       | `N`   | output |
| `alpha` | `float`        |       | scalar |
| `N`     | `int`          |       | size   |

`alpha` is passed by value, not as a pointer.

## Formula

```
C[i] = alpha * A[i] + B[i]    for i in [0, N)
```

## How to think about it

Like vector add, every element is independent, so one thread per element works. `alpha` is the same for every thread. It arrives as a kernel argument and needs no memory load per element.

The kernel is memory-bound: 12 bytes per element for one fused multiply-add. The main lesson is to do it in one pass. Computing `alpha * A` into a temporary and then adding `B` reads and writes memory twice, which is roughly 1.7 times the traffic.

## In an interview

The classic bandwidth test. Interviewers expect you to count bytes: two reads and one write per element.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Your SAXPY reaches 60% of the copy bandwidth. What would you check first?
- Why does an in-place write to `y` still cost a full read and a full write?
- How would you overlap a host-to-device copy of the next chunk with this kernel? (Streams and pinned memory.)
