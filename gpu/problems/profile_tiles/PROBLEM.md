# Profile and fix: slow tiles

**Level:** medium   **Teaches:** shared-memory banks, data layout inside a tile, a speed target

**Course:** read [Shared memory and tiling](#/gym/cuda/shared_lesson) in the CUDA course first. It explains how shared memory is split into banks, which is what this exercise is about.

## Task

The starter is a tiled matrix multiply that gives the right answer. It is also almost 4 times slower than the kernel from `matmul`, although it loads the same tiles and does the same arithmetic. Its author changed one thing, and the comment in the code explains why.

Find out why that change is slow on a GPU, and make the kernel run in **at most 8x the time of `torch.matmul`** on the same GPU. The test checks the result first and then the speed. The ordinary tiled kernel is fast enough, so you do not need the register tiles from the last steps of `matmul`.

## Example

```
A = [[1, 2],     B = [[5, 6],     C = [[19, 22],
     [3, 4]]          [7, 8]]          [43, 50]]
```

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

Shared memory is split into **32 banks**. Word 0 is in bank 0, word 1 in bank 1, word 31 in bank 31, and word 32 is in bank 0 again:

```
bank of a float  =  (its index in the shared array) % 32
```

Each bank delivers one word per cycle. When the 32 threads of a warp read 32 different banks, or all the same word, the load takes one cycle. When they read different words of **one** bank, the load is repeated 32 times.

So for each shared load in the inner loop, do this on paper:

1. Fix `k` and `y`. The threads of one warp differ only in `x`, from 0 to 31.
2. Write down the index in the array that thread `x` reads.
3. Take it modulo 32. How many different banks do you get?

A CPU has one thread that walks along `k`, so neighbours in `k` should be neighbours in memory. A warp has 32 threads that read **at the same moment**, so ask what is next to each other across the threads.

If you can profile, tick **Profile the bench with Nsight Compute**. Look at the main warp stall before and after your fix.

## In an interview

"Your shared-memory kernel is slower than you computed. What do you check?" Bank conflicts are one of the first answers, and they want to see you calculate one.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Which of the two loads in the inner loop conflicts, and how many cycles does each take?
- There are two fixes: another layout, or one extra column of padding. Why does the padding work?
- Why is there no conflict when all 32 threads read the same word?
