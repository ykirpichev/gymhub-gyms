#### Approach

Reduce `|w|` along each row for the scale, divide with broadcasting, round, clip, and measure. The clip never
triggers for symmetric scaling from the row maximum, but keep it: with a scale chosen by percentile or by an error
search (as GPTQ and AWQ do), values beyond the range must saturate.

The third test is the lesson: the row with an 8.0 outlier quantizes its small weights to a handful of levels
(`0.125 / (8/127)` is about 2), while the second row keeps full resolution because it has its own scale. Per-tensor
scaling would have given the second row a step of `8/127`, larger than any of its weights.

#### Pitfalls

- A zero row dividing by zero.
- Python's `round` and NumPy's `round` both round halves to even; `int(x + 0.5)` does not, and it is wrong for negatives.

**Interview focus:** granularity of the scale and why outliers matter.
