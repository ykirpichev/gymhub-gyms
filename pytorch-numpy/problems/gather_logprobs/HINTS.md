## Hint 1

Log-softmax per row: `x - m - np.log(np.exp(x - m).sum(1, keepdims=True))` with `m = x.max(1, keepdims=True)`.

## Hint 2

Pick one entry per row with `logp[np.arange(N), targets]`.
