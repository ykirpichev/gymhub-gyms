# Backpropagate through a convolution

The [forward pass](#/gym/ml-coding/conv2d) computed, for each image `n` and output channel `c`,

```
y[n, c, i, j] = bias[c] + Σ x_pad[n, ic, i*stride + u, j*stride + v] * weight[c, ic, u, v]
```

where the sum runs over `ic`, `u` and `v`, and `x_pad` is `x` with `padding` zeros on each side of both spatial axes.

Write `solve(x, weight, bias, stride, padding, grad_y)`. `grad_y` is the gradient of a scalar loss with respect to `y`. Return `(dx, dweight, dbias)`, float arrays with the shapes of `x`, `weight` and `bias`.

- `x`: `N × C_in × H × W`
- `weight`: `C_out × C_in × kH × kW`
- `grad_y`: `N × C_out × H_out × W_out`, with `H_out = (H + 2 * padding - kH) // stride + 1` and `W_out` alike.

All inputs are valid. When the stride does not divide evenly, the last rows or columns of `x_pad` are never read, and their gradient is 0.

```
solve([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], [[[[1, 2], [3, 4]]]], [0], 1, 0, [[[[1, 0], [0, 2]]]])
-> dx      = [[[[1, 2, 0], [3, 6, 4], [0, 6, 8]]]]
   dweight = [[[[11, 14], [20, 23]]]]
   dbias   = [3]
```

A loop over output positions is fine. Do not loop over images or channels: one test has 32 images and 64 channels and must finish in 10 seconds.

**Follow-ups** (answered in the worked solution)

- Which part of this function is a transposed convolution?
- How would you check the result without a deep-learning framework?
- What must the forward pass keep in memory for this function?
