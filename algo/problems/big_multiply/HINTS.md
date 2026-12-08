# Hints for Multiply numbers too big for a register

## Hint 1

Split both numbers in the middle. How many products of half-size numbers does the textbook expansion need, and which sum could replace two of them?

## Hint 2

Store digits in groups ("limbs") of 4 decimal digits, least significant first, and do not carry inside the
recursion: coefficients may grow past 10⁴ and even go negative briefly, and one carry pass at the end fixes them.

## Hint 3

Recursion: if the length is at most 32 limbs, multiply schoolbook. Otherwise split at `h = n // 2`, compute
`z0 = x0·y0`, `z2 = x1·y1`, `z1 = (x0 + x1)(y0 + y1) − z0 − z2`, and add `z0`, `z1` shifted by `h`, `z2` shifted by
`2h`.
