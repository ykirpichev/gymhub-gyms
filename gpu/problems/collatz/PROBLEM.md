# Collatz step counts

**Level:** medium   **Teaches:** warp divergence, lane utilization, 64-bit integers, bit tricks

**Course:** read [How the GPU runs your threads](#/gym/cuda/execution_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Take a positive whole number `n`. If it is even, halve it. If it is odd, replace it with `3n + 1`. Repeat until it is 1, and count the steps. Do this for every value of `A`, and write the counts to `S`.

Some numbers take 5 steps and some take 500, and nobody knows in advance which. That makes this small puzzle a good test of how a GPU copes when threads that run together have different amounts of work.

## Example

```
A = [1, 2, 3, 6,  7,  27]
S = [0, 1, 7, 8, 16, 111]

3 -> 10 -> 5 -> 16 -> 8 -> 4 -> 2 -> 1      7 steps
```

If these six values ran in one warp, the warp would loop 111 times. The lane with `A = 2` works in one of those rounds and waits in the other 110.

## Arguments

| Name | Type         | Shape | Role   |
| ---- | ------------ | ----- | ------ |
| `A`  | `const int*` | `N`   | input  |
| `S`  | `int*`       | `N`   | output |
| `N`  | `int`        |       | size   |

Every `A[i]` is between 1 and 2²⁰. The values on the way can be far larger: some pass 2³², so keep `n` in an `unsigned long long`. The check is exact.

## Formula

```
steps(1) = 0
steps(n) = 1 + steps(n / 2)       if n is even
steps(n) = 1 + steps(3n + 1)      if n is odd
S[i] = steps(A[i])
```

## How to think about it

The other exercises of this track give every thread the same amount of work. Here the loop length depends on the data. The 32 lanes of a warp run together, so the warp keeps looping until its slowest lane is done, and lanes that finished early sit idle.

For the benchmark's random values the average count is about 132 steps, but the average of the *largest* count among 32 values is about 263. So a kernel with one value per thread uses only half of its lanes. That is the price of **divergence**, and you can compute it before you write any code.

There are two ways to win time back:

- **Balance the work.** Give each lane a list of values, and let it move on to its next value as soon as it finishes one.
- **Do less work.** An odd `n` is always followed by an even number, and an even number may be halved several times in a row. Find a way to take all those halvings in one go.

Try both and measure each on its own. Predict which one wins before you run it.

## In an interview

A small kernel that opens the discussion of warp divergence: what it is, how to measure it, and when it is worth fixing.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Is `n % 2 ? 3 * n + 1 : n / 2` a divergent branch?
- How would you measure lane utilization in a profiler?
- Would sorting the inputs help? By what key?
