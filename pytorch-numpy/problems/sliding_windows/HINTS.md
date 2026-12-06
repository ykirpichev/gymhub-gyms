## Hint 1

The number of windows is `(len(x) - window) // step + 1` when `window <= len(x)`.

## Hint 2

`np.lib.stride_tricks.sliding_window_view(x, window)[::step]` is a view; take `.mean(axis=1)` of it.
