## Hint 1

The scores keep `b, h, i, j` and contract over `d`: `np.einsum("bihd,bjhd->bhij", q, k)`.

## Hint 2

Softmax over the last axis (keys), subtracting the max with `keepdims=True` first.
