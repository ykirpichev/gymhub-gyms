# Hints for Collatz step counts

Each `## Hint` section is revealed one at a time by `gpu-gym hint collatz`.

## Hint 1

One value per thread: `unsigned long long n = A[i]; int s = 0; while (n != 1) { n = (n & 1) ? 3 * n + 1 : n >> 1; ++s; } S[i] = s;`, inside `if (i < N)`. If the case "values that climb past 32 bits" fails or never ends, look at the type of `n` and of the expression `3 * n + 1`.

## Hint 2

Several halvings in a row are one right shift, by the number of trailing zero bits of `n`. `__ffsll(n)` returns the position of the lowest set bit, counted from 1, so `z = __ffsll(n) - 1` is that number. Shift by `z` and add `z` to the count.

## Hint 3

Shift out the zeros once before the loop, so `n` is odd at the top of every iteration. Each iteration is then: `n = 3 * n + 1`, count its trailing zeros `z`, `n >>= z`, and add `z + 1` steps. The loop runs once per odd number on the path instead of once per step.

## Hint 4

To balance the work, launch a fixed number of blocks and give lane `i` the values `i`, `i + stride`, `i + 2 * stride`, with `stride = gridDim.x * blockDim.x`. When a lane reaches 1, it stores its count, loads the next value and stays in the loop. Think about what the other 31 lanes do during that load.
