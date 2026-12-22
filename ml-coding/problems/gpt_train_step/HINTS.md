## Hint 1
Write each layer as a function that returns its output and a `back` function: `back(grad_out)` returns the gradient of the input and a dict of parameter gradients. The model is then a list of `back` functions called in reverse.

## Hint 2
Start from the logits. `d_logits = (p - onehot) / (B * (T - 1))` for the first `T - 1` positions and 0 at the last one.

## Hint 3
At a residual connection `y = x + f(x)`, the gradient of `x` is `dy + back(dy)`.

## Hint 4
`wte` is used twice. Its gradient is `d_logitsᵀ @ h` summed over the batch, plus the gradient of the embedded tokens added at their ids with `np.add.at`. The rows of `wpe` from `T` on get 0.
