# Vector add

**Level:** easy   **Teaches:** one thread per element, grid and block indexing, bounds checks

**Course:** read [Your first kernels](#/gym/cuda/model_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Add two arrays of `N` numbers, element by element. It is the "hello world" of GPU programming: on a CPU you would write one loop, and here you write the *body* of that loop and start one thread for every element.

You write two things. The kernel is what a single thread does: work out which element is yours, check that it exists, add. `solve` starts enough threads and waits for them.

## Example

```
A = [1, 2, 3]
B = [4, 5, 6]
C = [5, 7, 9]
```

Suppose blocks had only 2 threads. Three elements need 2 blocks, which is 4 threads:

| Block | Thread | Element `i` | What it does |
| ----- | ------ | ----------- | ------------ |
| 0     | 0      | 0           | `C[0] = 1 + 4` |
| 0     | 1      | 1           | `C[1] = 2 + 5` |
| 1     | 0      | 2           | `C[2] = 3 + 6` |
| 1     | 1      | 3           | nothing: there is no element 3 |

## Arguments

| Name | Type           | Shape | Role   |
| ---- | -------------- | ----- | ------ |
| `A`  | `const float*` | `N`   | input  |
| `B`  | `const float*` | `N`   | input  |
| `C`  | `float*`       | `N`   | output |
| `N`  | `int`          |       | size   |

## Formula

```
C[i] = A[i] + B[i]    for i in [0, N)
```

## How to think about it

Every output depends on one element of `A` and one of `B`, and on nothing else. There is nothing to share, so give each element its own thread.

The launch rounds the thread count up to a whole number of blocks, so the last block usually has threads past the end of the arrays. Those threads must do nothing.

There is almost no arithmetic: one add per 12 bytes moved. The speed limit is memory bandwidth, not compute. A good kernel reads and writes each byte once, with neighbouring threads touching neighbouring addresses.

## In an interview

The opener of many kernel rounds: write it on paper with the index, the bounds check and the launch configuration, then say why it can't beat memory bandwidth.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- What is the arithmetic intensity, and the lowest time for 2^28 floats at 3 TB/s?
- How would you size the grid: one thread per element, or a grid-stride loop with a few blocks per SM?
- Would `float4` loads help, and what do they require of the pointers and `n`?
