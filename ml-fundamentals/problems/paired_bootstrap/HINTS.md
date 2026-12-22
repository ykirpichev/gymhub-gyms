## Hint 1

Work with the per-example differences `a[i] - b[i]`; resampling them keeps the pairs together.

## Hint 2

`lower` uses `floor`, `upper` uses `ceil(...) - 1`: with four resamples and `alpha = 0.5` they are the second and third.
