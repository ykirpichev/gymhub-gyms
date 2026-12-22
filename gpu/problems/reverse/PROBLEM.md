# Reverse a vector

**Level:** easy   **Teaches:** index mapping, coalesced reads and writes

**Course:** read [Your first kernels](#/gym/cuda/model_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Copy `A` into `B` backwards: the last element of `A` comes first in `B`. `A` itself stays unchanged.

The only new step is the index. Each thread still writes one element, but it reads from a different place than it writes to.

## Example

```
A = [1, 2, 3, 4, 5]        N = 5
B = [5, 4, 3, 2, 1]

thread 0 writes B[0] and reads A[4]
thread 1 writes B[1] and reads A[3]
thread 4 writes B[4] and reads A[0]
```

## Arguments

| Name | Type           | Shape | Role   |
| ---- | -------------- | ----- | ------ |
| `A`  | `const float*` | `N`   | input  |
| `B`  | `float*`       | `N`   | output |
| `N`  | `int`          |       | size   |

## Formula

```
B[i] = A[N - 1 - i]    for i = 0 .. N-1
```

## How to think about it

Every output depends on exactly one input, so give each thread one index `i`. Thread `i` reads `A[N - 1 - i]` and writes `B[i]`.

Check the memory pattern. Neighbouring threads in a warp write neighbouring addresses of `B`, and they read neighbouring addresses of `A`, just in descending order. The hardware still combines those reads into a few wide transactions. So the simple version already runs close to the copy speed of the GPU. The rest is about moving more bytes per instruction.

## In an interview

A small indexing puzzle that hides a memory-access question: reading forward and writing backward, are both coalesced?

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Do it in place with half the threads. What must each thread do, and is there a race?
- Reverse within blocks through shared memory. When does that beat the direct version?
- What happens at the middle element when `n` is odd?
