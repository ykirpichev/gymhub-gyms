# Profile and fix: row sums

**Level:** medium   **Teaches:** reading an Nsight Compute summary, grid size and waves, coalescing, one block per row

**Course:** read [Hands-on: Nsight Compute](#/gym/cuda/ncu_lesson) in the CUDA course first. This exercise is the lab half of that lesson: the profiler tells you what is wrong, you fix it, and the grader checks the speed.

## Task

The starter already computes the right answer: `out[r]` is the sum of row `r` of `X`. It is just very slow. Profile it, find what limits it, and change it until it runs in **at most 2x the time of `torch.sum(X, dim=1)`** on the same GPU.

Unlike the other exercises, `test` here checks speed as well as correctness. It times your kernel and `torch.sum` on the benchmark input in the same run (medians of 7 runs each, L2 flushed before each) and passes only when your time is at most twice PyTorch's. Because both run on your GPU, the target means the same thing on a laptop card, a Jetson or an H100.

## Example

```
X = [[1, 2, 3],
     [-1, 0.5, 4]]
out = [6, 3.5]
```

## Arguments

| Name   | Type           | Shape          | Role   |
| ------ | -------------- | -------------- | ------ |
| `X`    | `const float*` | `rows x cols`  | input  |
| `out`  | `float*`       | `rows`         | output |
| `rows` | `int`          |                | size   |
| `cols` | `int`          |                | size   |

`X` is row-major: element `(r, c)` is at `X[r * cols + c]`. `rows >= 1`, `cols >= 1`. `out` is not zeroed before your call.

## Formula

```
out[r] = X[r][0] + X[r][1] + ... + X[r][cols - 1]
```

The checker allows `atol = 1e-2`, `rtol = 1e-4`, so you may add in any order.

## The workflow

1. Run **test** on the starter as it is. Every case passes, then the speed check fails and prints both times.
2. Run **bench** with **Profile the bench with Nsight Compute** ticked (on your own machine: `gpu-gym bench profile_row_sums --profile`). The summary names the grid and block, achieved occupancy, how busy the SMs and the memory system were, and the main warp stall.
3. Write down what you expect to change before you edit anything: which number should go up, and roughly to what.
4. Fix the kernel, then bench and profile again and compare with your prediction.
5. Run **test** until it says `target met`.

The benchmark input is 1024 rows of 32768 floats (128 MiB). Look at the grid size the profiler reports and ask how many warps that gives each SM. Then look at which addresses the 32 threads of one warp read in the same loop iteration.

## What the profiler should show when you are done

- Memory busy well above SM busy, at a large fraction of its peak: a memory-bound kernel running near the roof.
- A grid with at least as many blocks as the GPU has SMs, and more warps per SM than the starter's.
- The main stall may still be `long_scoreboard` (waiting for memory). That is normal for a kernel whose only job is to read memory: the question is whether the memory system is busy, not whether warps wait.

Profiling needs access to the GPU's performance counters. If the summary says it is unavailable, the hint it prints tells the machine's owner what to change (the [Hands-on: Nsight Compute](#/gym/cuda/ncu_lesson) lesson explains it too). You can still solve the exercise from the timings alone.

## Tests

- Correctness: the example, `1x1`, `1x4097`, `3x1000`, `64x33`, `257x512` and `5x4096`.
- Speed: `1024 x 32768`, your median time at most 2.0x `torch.sum`'s median time.

## In an interview

"Here is a slow kernel and its profile. What is wrong?" is a common GPU interview question. The answer they want has a number in it: how many warps per SM, how many sectors per request, what fraction of peak bandwidth.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- The starter launches 4 blocks of 256 threads for this input. What fraction of an H100's 132 SMs does any work?
- In the starter, how many bytes apart are the addresses that neighbouring threads of a warp read? How many 32-byte sectors does one warp-wide load touch, and how many of those bytes are used in that instruction?
- Why can L1 hide part of that waste for a small grid and not for a large one?
- Your fixed kernel reads 128 MiB. At your GPU's copy bandwidth, what is the fastest it could possibly run?
