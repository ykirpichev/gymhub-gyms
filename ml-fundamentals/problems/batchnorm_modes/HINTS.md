## Hint 1

`x.mean(axis=(0, 2, 3))` gives one number per channel; reshape it to `(1, C, 1, 1)` to broadcast.

## Hint 2

The two variances differ by the factor `n / (n − 1)`, with `n = batch · height · width`.
